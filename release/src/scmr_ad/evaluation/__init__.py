"""Default frozen paper evaluation (224x224 / CFM99)."""
def evaluate_and_save(*args, **kwargs):
    from .paper224 import evaluate_and_save as fn
    return fn(*args, **kwargs)

def validate_evaluation(*args, **kwargs):
    from .paper224 import validate_evaluation as fn
    return fn(*args, **kwargs)

__all__ = ["evaluate_and_save", "validate_evaluation"]
