# This code is a part of Fulqrum.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.


import pytest

from fulqrum.gpu.distributed.exchange_plan import choose_exchange, two_level_obstacle

TWO_DOMAINS = ((0, 1), (2, 3))


def test_two_level_without_nccl_or_host_mpi_names_nccl():
    obstacle = two_level_obstacle(False, TWO_DOMAINS)
    assert "needs the NCCL backend" in obstacle
    assert two_level_obstacle(False, TWO_DOMAINS, False, True) == obstacle


def test_two_level_on_host_mpi_needs_an_explicit_request():
    assert "FQ_EXCHANGE=two_level" in two_level_obstacle(False, TWO_DOMAINS, True)
    assert two_level_obstacle(False, TWO_DOMAINS, True, True) is None
    assert two_level_obstacle(True, TWO_DOMAINS) is None


@pytest.mark.parametrize(
    "domains, text",
    [
        (None, "at least two shared-memory domains"),
        (((0, 1, 2, 3),), "at least two shared-memory domains"),
        (((0,), (1,), (2,), (3,)), "two or more ranks"),
    ],
)
def test_two_level_domain_obstacles(domains, text):
    assert text in two_level_obstacle(True, domains)


def test_choose_exchange():
    assert choose_exchange("ring", True, TWO_DOMAINS) == ("ring", "FQ_EXCHANGE=ring")
    name, reason = choose_exchange("auto", False, TWO_DOMAINS)
    assert name == "ring"
    assert "needs the NCCL backend" in reason
    name, reason = choose_exchange("two_level", False, TWO_DOMAINS, True)
    assert (name, reason) == ("two_level", "2 shared-memory domains with host_mpi")
    with pytest.raises(ValueError, match="FQ_EXCHANGE=two_level cannot run"):
        choose_exchange("two_level", False, TWO_DOMAINS)


def _wide_schedule(size, sources_by_rank, width, elems=None):
    from fulqrum.gpu.distributed.exchange_plan import wide_waves

    elems = elems or [10 + r for r in range(size)]
    return [wide_waves(r, size, sources_by_rank, elems, width) for r in range(size)], elems


@pytest.mark.parametrize("width", [1, 2, 3, 7])
def test_wide_waves_cover_sources_and_pair_up(width):
    size = 8
    # rank r needs every other rank except its ring neighbour two steps ahead
    sources = [tuple(s for s in range(size) if s != r and s != (r + 2) % size) for r in range(size)]
    waves, elems = _wide_schedule(size, sources, width)
    for rank, rank_waves in enumerate(waves):
        received = [src for w in rank_waves for src, _slot, _n in w["sources"]]
        assert sorted(received) == sorted(sources[rank])
        for w in rank_waves:
            assert len(w["sources"]) <= width
            assert all(slot < width for _s, slot, _n in w["sources"])
    # every send has a matching receive in the same wave index range of shifts
    sends = {(r, int(d)) for r, rw in enumerate(waves) for w in rw for d in w["dst_ranks"]}
    receives = {(int(s), r) for r, rw in enumerate(waves) for w in rw for s in w["src_ranks"]}
    assert sends == receives


@pytest.mark.parametrize("width", [1, 2, 3, 5])
def test_wide_waves_node_aware_never_mix_and_pair_up(width):
    from fulqrum.gpu.distributed.exchange_plan import wide_waves

    nodes = 3
    per = 4
    size = nodes * per
    domains = tuple(tuple(range(n * per, (n + 1) * per)) for n in range(nodes))
    node_of = lambda r: r // per  # noqa: E731
    sources = [tuple(s for s in range(size) if s != r) for r in range(size)]
    elems = [10 + r for r in range(size)]
    waves = [wide_waves(r, size, sources, elems, width, domains=domains) for r in range(size)]
    # With full sources no wave is skipped, so wave t is the same item on every rank.
    assert len({len(w) for w in waves}) == 1
    for rank, rank_waves in enumerate(waves):
        received = [src for w in rank_waves for src, _slot, _n in w["sources"]]
        assert sorted(received) == sorted(sources[rank])
        for w in rank_waves:
            assert len(w["sources"]) <= width
            peers = [node_of(int(p)) == node_of(rank) for p in (*w["dst_ranks"], *w["src_ranks"])]
            assert all(peers) or not any(peers)
    for t in range(len(waves[0])):
        sends = {(r, int(d)) for r in range(size) for d in waves[r][t]["dst_ranks"]}
        receives = {(int(s), r) for r in range(size) for s in waves[r][t]["src_ranks"]}
        assert sends == receives


def test_wide_waves_node_aware_falls_back_on_unequal_domains():
    from fulqrum.gpu.distributed.exchange_plan import wide_shift_items

    items, local = wide_shift_items(1, 5, ((0, 1, 2), (3, 4)))
    assert local == 0
    assert items == [((1 + k) % 5, (1 - k) % 5) for k in range(1, 5)]


def test_wide_width_is_bounded_by_memory_peers_and_cap():
    from fulqrum.gpu.distributed.exchange_plan import wide_width

    assert wide_width(10, 1000, 15, 0.5, 8) == 8
    assert wide_width(100, 1000, 15, 0.5, 8) == 5
    assert wide_width(100, 1000, 3, 0.5, 8) == 3
    assert wide_width(100, 150, 15, 0.5, 8) == 0


def test_choose_exchange_wide_needs_nccl():
    assert choose_exchange("wide", True, None) == ("wide", "FQ_EXCHANGE=wide")
    with pytest.raises(ValueError, match="FQ_EXCHANGE=wide cannot run"):
        choose_exchange("wide", False, None)


def test_choose_exchange_node_wide_needs_nccl():
    assert choose_exchange("node_wide", True, None) == (
        "node_wide",
        "FQ_EXCHANGE=node_wide",
    )
    with pytest.raises(ValueError, match="FQ_EXCHANGE=node_wide cannot run"):
        choose_exchange("node_wide", False, None)


def _node_domains(nodes, per):
    return tuple(tuple(range(n * per, (n + 1) * per)) for n in range(nodes))


@pytest.mark.parametrize("nodes, per", [(2, 4), (3, 4), (4, 2)])
@pytest.mark.parametrize("sparse", [False, True])
def test_node_wide_covers_sources_once_and_pairs_up(nodes, per, sparse):
    """Simulate the exchange: every rank ends up with exactly the tiles it needs."""
    from fulqrum.gpu.distributed.exchange_plan import node_wide_rounds, wide_waves

    size = nodes * per
    domains = _node_domains(nodes, per)
    if sparse:
        sources = [
            tuple(s for s in range(size) if s != r and (s + r) % 3 != 0)
            for r in range(size)
        ]
    else:
        sources = [tuple(s for s in range(size) if s != r) for r in range(size)]
    elems = [10 + r for r in range(size)]
    max_elems = max(elems)
    node_of = lambda r: r // per  # noqa: E731
    rounds = [node_wide_rounds(r, domains, sources, elems) for r in range(size)]

    # Network transfers: sends and receives match, and stay between different nodes.
    sends = {(r, int(d)) for r in range(size) for rd in rounds[r] for d in rd["dst_ranks"]}
    receives = {(int(s), r) for r in range(size) for rd in rounds[r] for s in rd["src_ranks"]}
    assert sends == receives
    assert all(node_of(a) != node_of(b) for a, b in sends)
    # At most one remote tile per remote node crosses the network per rank.
    for r in range(size):
        assert sum(len(rd["src_ranks"]) for rd in rounds[r]) <= nodes - 1

    # The node allgather is agreed by every rank of a node, per round position.
    for node in domains:
        gathers = [[rd["allgather"] for rd in rounds[r]] for r in node]
        assert all(g == gathers[0] for g in gathers)

    # Data flow: a tile lands in slot i of the node, the allgather shares it.
    for r in range(size):
        got = []
        for k, rd in enumerate(rounds[r]):
            for src, slot, count in rd["sources"]:
                owner = domains[node_of(r)][slot]
                peer_round = rounds[owner][k]
                assert peer_round["allgather"]
                assert list(peer_round["src_ranks"]) == [src]
                assert int(peer_round["recv_displs"][0]) == slot * max_elems
                assert count == elems[src]
                got.append(src)
        on_node = wide_waves(r, size, sources, elems, 3, domains=domains, on_node_only=True)
        got += [src for w in on_node for src, _slot, _n in w["sources"]]
        assert sorted(got) == sorted(sources[r])


def test_node_wide_rejects_unequal_nodes():
    from fulqrum.gpu.distributed.exchange_plan import equal_node_domains, node_wide_rounds

    assert equal_node_domains(((0, 1, 2), (3, 4)), 5) is None
    assert equal_node_domains(((0,), (1,)), 2) is None
    assert equal_node_domains(None, 2) is None
    with pytest.raises(ValueError, match="equal-size"):
        node_wide_rounds(0, ((0, 1, 2), (3, 4)), [()] * 5, [1] * 5)


@pytest.mark.parametrize("nodes, per", [(2, 4), (3, 4), (4, 2)])
@pytest.mark.parametrize("sparse", [False, True])
def test_node_wave_matches_on_node_waves(nodes, per, sparse):
    """The allgather wave delivers the same on-node tiles as the point-to-point waves."""
    from fulqrum.gpu.distributed.exchange_plan import node_wave, wide_waves

    size = nodes * per
    domains = _node_domains(nodes, per)
    if sparse:
        sources = [
            tuple(s for s in range(size) if s != r and (s + r) % 3 != 0)
            for r in range(size)
        ]
    else:
        sources = [tuple(s for s in range(size) if s != r) for r in range(size)]
    elems = [10 + r for r in range(size)]
    plans = [node_wave(r, domains, sources, elems) for r in range(size)]
    for node in domains:
        assert len({len(plans[r]) for r in node}) == 1
    for r in range(size):
        node = domains[r // per]
        expected = sorted(
            src
            for w in wide_waves(r, size, sources, elems, 3, domains=domains, on_node_only=True)
            for src, _slot, _n in w["sources"]
        )
        got = []
        for item in plans[r]:
            assert item["allgather"] and item["copy_local"]
            assert item["own_slot"] == node.index(r)
            assert len(item["dst_ranks"]) == 0 and len(item["src_ranks"]) == 0
            for src, slot, count in item["sources"]:
                assert node[slot] == src and count == elems[src]
                got.append(src)
        assert sorted(got) == expected


def test_node_wave_dropped_when_nothing_is_needed():
    from fulqrum.gpu.distributed.exchange_plan import node_wave

    domains = _node_domains(2, 2)
    assert node_wave(0, domains, [()] * 4, [5] * 4) == []

