"""Feature reference for serving: training feature ranges, the out-of-distribution rule and evidence ranges.

Built from the train split (ranges, conditions, evidence distributions) and the validation split (the
out-of-distribution count threshold) by ``python -m ml.scripts.build_feature_reference``. The test split is
never read. The reference is a separate artifact: the frozen model release is not modified.
"""
