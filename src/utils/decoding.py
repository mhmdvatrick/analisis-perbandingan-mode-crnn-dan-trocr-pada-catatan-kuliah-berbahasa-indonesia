
import torch


def ctc_greedy_decode(
    logits,
    input_lengths,
    encoder
):
    """
    CTC Greedy Decoder.

    logits:
        [batch, time_steps, num_classes]

    input_lengths:
        Panjang urutan valid setiap gambar.
    """

    predictions = logits.argmax(dim=-1)

    decoded_texts = []

    for batch_idx in range(predictions.size(0)):

        length = int(input_lengths[batch_idx])

        indices = predictions[
            batch_idx, :length
        ].tolist()

        previous = None
        decoded_indices = []

        for idx in indices:

            if idx != previous and idx != 0:
                decoded_indices.append(idx)

            previous = idx

        text = encoder.decode(decoded_indices)

        decoded_texts.append(text)

    return decoded_texts


def minimum_ctc_timesteps(target):
    """
    Jumlah timestep minimum untuk label CTC.

    Karakter berulang yang bersebelahan membutuhkan
    setidaknya satu blank di antaranya.
    """

    repeated = sum(
        target[i] == target[i - 1]
        for i in range(1, len(target))
    )

    return len(target) + repeated