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

#ifndef NNUE_PSQ_COMPACT_H_INCLUDED
#define NNUE_PSQ_COMPACT_H_INCLUDED

#include <array>
#include <cstdio>
#include <cstdlib>

#include "nnue_architecture.h"

namespace Stockfish::Eval::NNUE::PsqCompact {

constexpr IndexType Categories = 11;
constexpr IndexType BucketSize = Categories * 64;
constexpr u16       Missing    = 65535;
static_assert(PSQFeatureSet::BlockDimensions == 32 * BucketSize);
static_assert(PSQFeatureSet::NumBlocks == 3);
static_assert(L1 == 1024 && sizeof(WeightType) == 1);

constexpr bool keep(int block, IndexType row) {
    const auto category = (row % BucketSize) / 64;
    const auto square   = row % 64;
    if (PSQFeatureSet::CompactPawns && category < 2 && (square < 8 || square >= 56))
        return false;
    if (block == 0 && category >= 6 && category <= 9)
        return false;
    return block != 1 || category != 9;
}

struct Layout {
    std::array<std::array<u16, BucketSize>, 3> map{};
    std::array<IndexType, 3>                   stride{};
    std::array<IndexType, 4>                   offsets{};
};

inline constexpr auto Tables = [] {
    Layout result{};
    for (int block = 0; block < 3; ++block)
    {
        IndexType count = 0;
        for (IndexType row = 0; row < BucketSize; ++row)
            result.map[block][row] = keep(block, row) ? u16(count++) : Missing;
        result.stride[block]      = count;
        result.offsets[block + 1] = result.offsets[block] + 32 * count;
    }
    return result;
}();

static_assert(Tables.offsets[1] == 14336);
static_assert(Tables.offsets[2] == 34816);
static_assert(Tables.offsets[3] == 57344);
constexpr IndexType Rows = Tables.offsets[3];

constexpr u16 index(int block, IndexType row) {
    if (block < 0 || block >= 3 || row >= PSQFeatureSet::BlockDimensions)
        return Missing;
    const u16 local = Tables.map[block][row % BucketSize];
    return local == Missing ? Missing : u16((row / BucketSize) * Tables.stride[block] + local);
}

}  // namespace Stockfish::Eval::NNUE::PsqCompact
#endif
