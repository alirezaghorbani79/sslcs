"""Operator-feedback loop.

Operators label wrong outputs, the teacher turns batches of labels into typed skill patches, and a
regression gate accepts a patch only if cases that were already correct stay correct.
"""
