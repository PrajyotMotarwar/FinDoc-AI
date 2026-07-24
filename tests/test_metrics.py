from src.evaluation.metrics import cer, wer, numeric_accuracy
def test_wer_identity(): assert wer("revenue grew", "revenue grew") == 0
def test_cer_identity(): assert cer("revenue", "revenue") == 0
def test_numeric_accuracy(): assert numeric_accuracy("2024 100", "2024 90") == .5
