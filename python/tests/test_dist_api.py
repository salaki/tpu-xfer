"""The Python signatures that the lanes of the distributed primitives build against."""

import inspect

from tpu_xfer import dist


def test_a_pull_names_the_peer_that_gave_the_grant():
    params = list(inspect.signature(dist.Exchange.pull).parameters)
    assert params == ["self", "source", "peer", "grant", "into"]


def test_a_scatter_and_an_offer_can_be_pending():
    for fn in (dist.scatter, dist.Exchange.offer):
        param = inspect.signature(fn).parameters["pending"]
        assert param.default is False
