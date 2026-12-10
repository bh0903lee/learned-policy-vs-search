"""Stage 5r: realb own-network learner with unique training target ids (fix of the own_dagger_1x design defect, 11-27).

Separate package with its own producer digest (``real_uid.source_digest``); the Stage 5 (``mlj_stage5``) and Stage 5x
(``mlj_stage5x``) packages are imported read only and their producer digests are unchanged. See README.md.
"""
