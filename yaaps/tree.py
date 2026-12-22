"""
Neighbour tree of a 2D slice through an octree mesh.

Dumps written without ghost zones leave a gap of one cell between the cell
centres of adjacent meshblocks, so nothing can be interpolated there from a
single block. :class:`BlockTree` closes the gap: it finds every block's
neighbours from the logical locations stored in the dump (one dict lookup
each, no geometric search), synthesises ghost layers from them, and locates
the block that owns a point by descending the refinement levels.
"""

import numpy as np

_BIG = 1 << 32  # packs a logical location (i, j) into one sortable integer
_DIRS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]


def _slab(d: int, n: int, ng: int) -> np.ndarray:
    """Block-local cell indices of the ghost slab on side `d` (-1, 0, +1) of an axis."""
    return np.arange(-ng, 0) if d < 0 else np.arange(n, n + ng) if d > 0 else np.arange(n)


class BlockTree:
    """
    Neighbour lookup, ghost-zone synthesis and point location for one dump.

    Args:
        lloc: (n_mb, 2) logical locations of the blocks along the two
            in-plane axes, counted at each block's own level.
        levels: (n_mb,) refinement level of each block (0 = root grid).
        x, y: (n_mb, n) cell-centre coordinates of each block, without ghosts.

    A slice holds one block per in-plane logical location, and neighbouring
    blocks differ by at most one level; both are what the codes write.
    """

    def __init__(self, lloc: np.ndarray, levels: np.ndarray, x: np.ndarray, y: np.ndarray):
        self.lloc = np.asarray(lloc, dtype=np.int64)
        self.levels = np.asarray(levels, dtype=np.int64)
        self.index = {
            (lev, i, j): m
            for m, (lev, (i, j)) in enumerate(
                zip(self.levels.tolist(), self.lloc.tolist(), strict=True)
            )
        }
        # domain origin and root-block width per axis, from the first block
        self.origin, self.width = [], []
        for d, c in enumerate((x, y)):
            h = c[0, 1] - c[0, 0]
            w = h * c.shape[1]
            self.origin.append(c[0, 0] - 0.5 * h - self.lloc[0, d] * w)
            self.width.append(w * 2.0 ** self.levels[0])
        # per level: sorted packed locations and the blocks they belong to
        self._by_level = {}
        for lev in np.unique(self.levels):
            mbs = np.flatnonzero(self.levels == lev)
            keys = self.lloc[mbs, 0] * _BIG + self.lloc[mbs, 1]
            order = np.argsort(keys)
            self._by_level[int(lev)] = (keys[order], mbs[order])

    def locate(self, xp: np.ndarray, yp: np.ndarray) -> np.ndarray:
        """Return the index of the block containing each point (-1 outside the mesh)."""
        owner = np.full(xp.shape, -1, dtype=np.int64)
        for lev, (keys, mbs) in self._by_level.items():
            scale = 2.0**lev
            i = np.floor((xp - self.origin[0]) * scale / self.width[0]).astype(np.int64)
            j = np.floor((yp - self.origin[1]) * scale / self.width[1]).astype(np.int64)
            key = i * _BIG + j
            pos = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
            hit = keys[pos] == key
            owner[hit] = mbs[pos[hit]]
        return owner

    @staticmethod
    def pad_coords(x: np.ndarray, ng: int) -> np.ndarray:
        """Extend (n_mb, n) cell-centre coordinates by `ng` cells on both sides."""
        h = (x[:, 1] - x[:, 0])[:, None]
        k = np.arange(1, ng + 1)
        return np.concatenate((x[:, :1] - h * k[::-1], x, x[:, -1:] + h * k), axis=1)

    def pad(self, data: np.ndarray, ng: int = 1) -> np.ndarray:
        """
        Return (n_mb, na, nb) block data with `ng` ghost layers added per side.

        Ghost cells are copied from a neighbour on the same level, averaged
        from a finer one, and interpolated bilinearly from a coarser one. All
        three are exact for a linear field. Cells beyond the domain boundary
        repeat the edge value.
        """
        na, nb = data.shape[1:]
        if na % 2 or nb % 2 or 2 * ng > min(na, nb):
            raise ValueError(f"Cannot build {ng} ghost layers for {na}x{nb} blocks")
        out = np.pad(data, ((0, 0), (ng, ng), (ng, ng)), mode="edge")
        # coarse blocks first: a fine block interpolates in the finished
        # padded array of its coarser neighbour
        for m in np.argsort(self.levels, kind="stable").tolist():
            lev = int(self.levels[m])
            i, j = self.lloc[m].tolist()
            for di, dj in _DIRS:
                a, b = _slab(di, na, ng), _slab(dj, nb, ng)
                dst = out[m, a[0] + ng : a[-1] + ng + 1, b[0] + ng : b[-1] + ng + 1]
                if (q := self.index.get((lev, i + di, j + dj))) is not None:
                    dst[:] = data[q][np.ix_(a - di * na, b - dj * nb)]
                    continue
                ga, gb = i * na + a, j * nb + b  # cell indices counted over the whole level
                qi, qj = (i + di) >> 1, (j + dj) >> 1
                if (q := self.index.get((lev - 1, qi, qj))) is not None:
                    # this cell's centre sits a quarter coarse cell off a coarse centre
                    la, lb = ((ga - 1) >> 1) - qi * na + ng, ((gb - 1) >> 1) - qj * nb + ng
                    wa = np.where(ga % 2, 0.25, 0.75)[:, None]
                    wb = np.where(gb % 2, 0.25, 0.75)[None, :]
                    src = out[q]
                    dst[:] = (1 - wa) * (
                        (1 - wb) * src[np.ix_(la, lb)] + wb * src[np.ix_(la, lb + 1)]
                    ) + wa * ((1 - wb) * src[np.ix_(la + 1, lb)] + wb * src[np.ix_(la + 1, lb + 1)])
                    continue
                # finer neighbours: average their 2x2 cells under each ghost cell
                fi, fj = 2 * ga // na, 2 * gb // nb
                for qi in np.unique(fi).tolist():
                    for qj in np.unique(fj).tolist():
                        if (q := self.index.get((lev + 1, qi, qj))) is None:
                            continue
                        sa, sb = np.flatnonzero(fi == qi), np.flatnonzero(fj == qj)
                        a0, b0 = 2 * ga[sa[0]] - qi * na, 2 * gb[sb[0]] - qj * nb
                        fine = data[q][a0 : a0 + 2 * len(sa), b0 : b0 + 2 * len(sb)]
                        dst[np.ix_(sa, sb)] = fine.reshape(len(sa), 2, len(sb), 2).mean((1, 3))
        return out
