"""Category-weighted sampling of GenEval prompt records."""

TAGS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")


def sample_prompt(pools, weights, rng):
    tags = [tag for tag in TAGS if weights.get(tag, 0) > 0]
    tag = rng.choices(tags, weights=[weights[t] for t in tags], k=1)[0]
    return rng.choice(pools[tag])
