"""Fresh, matched reference-mass interventions on the existing copy task."""
import copy_task

SEEDS = tuple(126001 + 10*j for j in range(20))


def condition(index):
    block, arm = divmod(index, 4)
    return dict(index=index, seed=SEEDS[block], anchor="ABCD"[arm],
                kappa=(.1, .1, .01, 0.)[arm], scale=(1., .1, 1., 1.)[arm],
                competitor=-1.7, temperature=copy_task.TEMPERATURE)
