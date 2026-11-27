import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L)
    """
    n = len(seqs)

    # Determine maximum sequence length
    if max_len is None:
        L = max((len(seq) for seq in seqs), default=0)
    else:
        L = max_len

    # Initialize padded array
    result = np.full((n, L), pad_value, dtype=int)

    # Copy sequences into the array
    for i, seq in enumerate(seqs):
        length = min(len(seq), L)
        result[i, :length] = seq[:length]

    return result