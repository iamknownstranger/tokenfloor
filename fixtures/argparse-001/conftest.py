# Present so pytest puts the repository root on sys.path and ``import flagparse``
# works without an install step. Tier-1 fixtures stay installation-free on purpose:
# the sandbox has no network, so ``pip install`` is not an option there.
