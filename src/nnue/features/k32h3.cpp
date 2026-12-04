/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

//Definition of input features K32H3 of NNUE evaluation function

#include "k32h3.h"

#include <array>
#include <cstdio>
#include <cstdlib>

#if defined(USE_AVX512ICL)
    #include "../../bitboard.h"
#endif
#include "../../misc.h"
#include "../../position.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish::Eval::NNUE::Features {

#if defined(USE_AVX512ICL)
void K32H3::write_indices(const std::array<Piece, SQUARE_NB>& oldPieces,
                          const std::array<Piece, SQUARE_NB>& newPieces,
                          Bitboard                            removedBB,
                          Bitboard                            addedBB,
                          Color                               perspective,
                          Square                              ksq,
                          int                                 block,
                          IndexList&                          removed,
                          IndexList&                          added) {

    auto* write_removed = removed.make_space(popcount(removedBB));
    auto* write_added   = added.make_space(popcount(addedBB));

    const __m512i vecOldPieces = _mm512_loadu_si512(oldPieces.data());
    const __m512i vecNewPieces = _mm512_loadu_si512(newPieces.data());

    alignas(64) static constexpr auto pieceOffsets = [] {
        std::array<std::array<std::array<u16, PIECE_NB>, COLOR_NB>, NumBlocks> table{};
        for (int b = 0; b < NumBlocks; ++b)
            for (int c = 0; c < COLOR_NB; ++c)
                for (int pc = 0; pc < PIECE_NB; ++pc)
                    table[b][c][pc] = compact_piece_offset(b, Color(c), Piece(pc));
        return table;
    }();
    static constexpr std::array<int, NumBlocks> strides = {bucket_stride(0), bucket_stride(1),
                                                           bucket_stride(2)};
    const u16                                   flip    = 56 * perspective;
    const u16                                   orient  = u16(OrientTBL[ksq]) ^ flip;
    const u16     kingBucket = u16(KingBuckets[int(ksq) ^ flip] / PS_NB * strides[block]);
    const __m512i psi        = _mm512_castsi256_si512(
      _mm256_loadu_si256((const __m256i*) pieceOffsets[block][perspective].data()));
    const __m512i psi_plus_offset =
      _mm512_add_epi16(psi, _mm512_set1_epi16(u16(kingBucket + (CompactPawns ? 0 : orient))));
    #if defined(NNP_CHECK_DIRECT)
    for (Bitboard bb = removedBB; bb;)
    {
        const Square sq = pop_lsb(bb);
        if (!reachable(block, perspective, sq, oldPieces[sq]))
            std::abort();
    }
    for (Bitboard bb = addedBB; bb;)
    {
        const Square sq = pop_lsb(bb);
        if (!reachable(block, perspective, sq, newPieces[sq]))
            std::abort();
    }
    #endif

    __m512i removed_squares = _mm512_maskz_compress_epi8(removedBB, AllSquares);
    __m512i added_squares   = _mm512_maskz_compress_epi8(addedBB, AllSquares);
    __m512i removed_pieces  = _mm512_maskz_compress_epi8(removedBB, vecOldPieces);
    __m512i added_pieces    = _mm512_maskz_compress_epi8(addedBB, vecNewPieces);

    removed_squares = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(removed_squares));
    added_squares   = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(added_squares));
    removed_pieces  = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(removed_pieces));
    added_pieces    = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(added_pieces));

    const auto encode = [&](const __m512i squares, const __m512i pieces) {
        const __m512i offsets = _mm512_permutexvar_epi16(pieces, psi_plus_offset);
        if constexpr (CompactPawns)
            return _mm512_add_epi16(_mm512_xor_si512(squares, _mm512_set1_epi16(orient)), offsets);
        else
            return _mm512_xor_si512(squares, offsets);
    };
    const __m512i removed_indices = encode(removed_squares, removed_pieces);
    const __m512i added_indices   = encode(added_squares, added_pieces);

    _mm512_storeu_si512(write_removed, removed_indices);
    _mm512_storeu_si512(write_added, added_indices);
}
#endif

// Index of a feature within its block for a given king position and another piece on
// some square

IndexType K32H3::make_index(Color perspective, Square s, Piece pc, Square ksq, int block) {
    alignas(64) static constexpr auto offsets = [] {
        std::array<std::array<std::array<u16, PIECE_NB>, COLOR_NB * SQUARE_NB>, NumBlocks> table{};
        for (int b = 0; b < NumBlocks; ++b)
            for (int c = 0; c < COLOR_NB; ++c)
                for (int sq = 0; sq < SQUARE_NB; ++sq)
                {
                    const u16 flip       = 56 * c;
                    const u16 orient     = u16(OrientTBL[sq]) ^ flip;
                    const u16 kingBucket = u16(KingBuckets[sq ^ flip] / PS_NB * bucket_stride(b));
                    for (int p = 0; p < PIECE_NB; ++p)
                        table[b][c * SQUARE_NB + sq][p] =
                          u16(compact_piece_offset(b, Color(c), Piece(p)) + kingBucket
                              + (CompactPawns ? 0 : orient));
                }
        return table;
    }();
#if defined(NNP_CHECK_DIRECT)
    if (!reachable(block, perspective, s, pc))
    {
        std::fprintf(stderr, "NNP_FORBIDDEN block=%d piece=%d square=%d\n", block, int(pc), int(s));
        std::abort();
    }
#endif
    const u16 offset = offsets[block][perspective * SQUARE_NB + ksq][pc];
    if constexpr (CompactPawns)
        return u16(offset + (IndexType(s) ^ u16(OrientTBL[ksq]) ^ (56 * perspective)));
    else
        return IndexType(s) ^ offset;
}

// Get a list of indices for recently changed features

void K32H3::append_changed_indices(Color           perspective,
                                   Square          ksq,
                                   int             block,
                                   const DiffType& diff,
                                   IndexList&      removed,
                                   IndexList&      added) {
    removed.push_back(make_index(perspective, diff.from, diff.pc, ksq, block));
    if (diff.to != SQ_NONE)
        added.push_back(make_index(perspective, diff.to, diff.pc, ksq, block));

    if (diff.remove_sq != SQ_NONE)
        removed.push_back(make_index(perspective, diff.remove_sq, diff.remove_pc, ksq, block));

    if (diff.add_sq != SQ_NONE)
        added.push_back(make_index(perspective, diff.add_sq, diff.add_pc, ksq, block));
}

int K32H3::block(const Position& pos, Color perspective) {
    return pos.count<QUEEN>(~perspective) ? 2 : bool(pos.pieces(ROOK, QUEEN));
}

K32H3::BlockState K32H3::block_state(const Position& pos) {
    return {u8(block(pos, WHITE)), u8(block(pos, BLACK))};
}

bool K32H3::requires_refresh(const DiffType& diff,
                             Color           perspective,
                             int             blockBefore,
                             int             blockAfter) {
    return diff.pc == make_piece(perspective, KING) || blockBefore != blockAfter;
}

}  // namespace Stockfish::Eval::NNUE::Features
