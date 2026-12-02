import argparse
import torchvision.models as models

from gen_weights import quantize, generate_header, QUANTIZATION_SCALE, BIAS_SCALE

# Splits the quantized conv weights for a multi-PE AlexNet where every conv layer is split
# along C_in. PE i of conv layer L gets the input channels [i*C_in/n, (i+1)*C_in/n) of every
# output channel, so its weights keep the OIHW order with a smaller I: [C_out][C_in/n][K][K].
# With --round-robin, PE i gets the input channels i, i+n, i+2n, .. instead, in that order.
# Biases are only needed by the join that adds up the PEs' partial sums, so they are whole.
# The conv1 input is split the same way by gen_dataset.py --split-channels.
# The fc layers are written whole, unless --fc-pes splits them along C_out: PE i of fc layer L
# gets the output neurons [i*C_out/n, (i+1)*C_out/n), so its weights are a block of rows,
# [C_out/n][C_in], and its bias the same block.
# With --fc6-rows (needs --fc-pes), each fc6 block is written one pool5 row at a time, for an fc6 that
# takes pool5 row by row: [H][C_out/n][C][W] instead of [C_out/n][C][H][W] (the flattened pool5 is
# CHW, 256x6x6), so the weights of pool5 row h are one contiguous [C_out/n][C*W] matrix.

OUTPUT_DIR = './slices'

# conv layer: features index in the state_dict
CONV_LAYERS = {1: 0, 2: 3, 3: 6, 4: 8, 5: 10}
DEFAULT_PES = '3,8,4,6,4'

# fc layer: classifier index in the state_dict
FC_LAYERS = {6: 1, 7: 4, 8: 6}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Split the quantized AlexNet conv weights per PE, along C_in')
    parser.add_argument('--pes', default=DEFAULT_PES, help='PEs of conv1..conv5, comma separated')
    parser.add_argument('--round-robin', action='store_true',
                        help='PE i gets the input channels i, i+n, i+2n, .. instead of a contiguous block')
    parser.add_argument('--fc-pes', help='PEs of fc6..fc8, comma separated (default: whole, one PE)')
    parser.add_argument('--fc6-rows', action='store_true',
                        help='write each fc6 block per pool5 row, [H][C_out/n][C][W] (needs --fc-pes)')
    parser.add_argument('--output-dir', default=OUTPUT_DIR, help='directory to write .h files to')
    args = parser.parse_args()

    pes = [int(n) for n in args.pes.split(',')]
    if len(pes) != len(CONV_LAYERS):
        raise SystemExit(f'--pes needs {len(CONV_LAYERS)} values, got {len(pes)}')

    fc_pes = [int(n) for n in args.fc_pes.split(',')] if args.fc_pes else None
    if fc_pes and len(fc_pes) != len(FC_LAYERS):
        raise SystemExit(f'--fc-pes needs {len(FC_LAYERS)} values, got {len(fc_pes)}')
    if args.fc6_rows and not fc_pes:
        raise SystemExit('--fc6-rows needs --fc-pes')

    model = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
    model.eval()
    state = model.state_dict()

    for (layer, feat), n_pes in zip(CONV_LAYERS.items(), pes):
        w = quantize(state[f'features.{feat}.weight'], QUANTIZATION_SCALE)  # [C_out][C_in][K][K]
        b = quantize(state[f'features.{feat}.bias'], BIAS_SCALE)

        c_in = w.shape[1]
        if c_in % n_pes:
            raise SystemExit(f'conv{layer}: C_in = {c_in} is not divisible by {n_pes} PEs')

        d = c_in // n_pes
        for pe in range(n_pes):
            channels = slice(pe, None, n_pes) if args.round_robin else slice(pe*d, (pe + 1)*d)
            generate_header(f'c{layer}_{pe}_weight', w[:, channels], root=args.output_dir)

        generate_header(f'bias{layer}', b, root=args.output_dir)

    for k, (layer, cls) in enumerate(FC_LAYERS.items()):
        w = quantize(state[f'classifier.{cls}.weight'], QUANTIZATION_SCALE)  # [C_out][C_in]
        b = quantize(state[f'classifier.{cls}.bias'], BIAS_SCALE)

        if not fc_pes:
            generate_header(f'fc{layer}_weight', w, root=args.output_dir)
            generate_header(f'fc{layer}_bias', b, root=args.output_dir)
            continue

        c_out, n_pes = w.shape[0], fc_pes[k]
        if c_out % n_pes:
            raise SystemExit(f'fc{layer}: C_out = {c_out} is not divisible by {n_pes} PEs')

        d = c_out // n_pes
        for pe in range(n_pes):
            block = w[pe*d:(pe + 1)*d]                                      # [d][C_in]
            if layer == 6 and args.fc6_rows:
                block = block.reshape(d, 256, 6, 6).transpose(2, 0, 1, 3)   # [d][C][H][W] -> [H][d][C][W]
            generate_header(f'fc{layer}_{pe}_weight', block, root=args.output_dir)
            generate_header(f'fc{layer}_{pe}_bias', b[pe*d:(pe + 1)*d], root=args.output_dir)
