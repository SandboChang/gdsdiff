from gdsdiff._filled_coverage_audit import same_filled_coverage, same_orthogonal_filled_coverage


def rect(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def test_bridged_hole_matches_tiles_and_reversed_winding():
    # The path visits each end of the bridge; its nonzero region is a ring.
    ring = ((0, 0), (8, 0), (8, 8), (0, 8), (0, 2), (2, 2),
            (2, 6), (6, 6), (6, 2), (2, 2), (0, 2))
    tiles = (rect(0, 0, 2, 8), rect(2, 0, 6, 2), rect(6, 0, 8, 8), rect(2, 6, 6, 8))
    assert same_orthogonal_filled_coverage([ring], tiles)
    assert same_orthogonal_filled_coverage(reversed(tiles), [ring[::-1]])
    assert not same_orthogonal_filled_coverage([ring], [rect(0, 0, 8, 8)])


def test_union_is_independent_of_polygon_count_but_not_position():
    a, b = rect(0, 0, 2, 2), rect(2, 0, 4, 2)
    assert same_orthogonal_filled_coverage([a, a, b], [rect(0, 0, 4, 2)])
    assert not same_orthogonal_filled_coverage([a], [rect(1, 0, 3, 2)])


def test_cannot_verify_nonorthogonal_paths_with_winding_slabs():
    a = ((0, 0), (2, 0), (0, 2))
    assert not same_orthogonal_filled_coverage([a], [a])


def test_rational_slabs_verify_diagonal_fractures_not_equal_area():
    triangle = ((0, 0), (12, 0), (0, 12))
    pieces = (((0, 0), (12, 0), (5, 7)), ((0, 0), (5, 7), (0, 12)))
    assert same_filled_coverage([triangle], pieces[::-1])
    shifted = tuple((x + 1, y) for x, y in triangle)
    assert not same_filled_coverage([triangle], [shifted])
    # The two triangles cross at a fractional coordinate; no snapping.
    crossing = ((0, 1), (12, 1), (9, 11))
    assert same_filled_coverage([triangle, crossing], [crossing, *pieces])
    assert not same_filled_coverage([triangle, crossing], pieces)


def test_rational_slabs_preserve_a_sheared_hole_across_bridges_and_fractures():
    ring = ((0, 0), (8, 0), (8, 8), (0, 8), (0, 2), (2, 2),
            (2, 6), (6, 6), (6, 2), (2, 2), (0, 2))
    tiles = (rect(0, 0, 2, 8), rect(2, 0, 6, 2), rect(6, 0, 8, 8), rect(2, 6, 6, 8))
    shear = lambda path: tuple((x + y, y) for x, y in path)
    assert same_filled_coverage((shear(ring[::-1]),), map(shear, tiles))
    assert not same_filled_coverage((shear(ring),), (shear(rect(0, 0, 8, 8)),))
