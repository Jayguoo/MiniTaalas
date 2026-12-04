# SmolLM2-135M DDR3L Weight Export Specification

Documentation for exporting [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) checkpoints to the 256 MiB DDR3L binary layout consumed by [ddr3_seq_axi.sv](file:///C:/Users/Kaito/MiniTaalas/rtl/ddr3_seq_axi.sv) on the Digilent Arty A7-100T.

## 1. Exported Artifacts

Generated via [export_smollm2_q4.py](file:///C:/Users/Kaito/MiniTaalas/python/export_smollm2_q4.py):

| File | Matrix Weights | Tied Embed / LM Head | Image Size | Address Span |
| --- | --- | --- | --- | --- |
| `rtl_weights/smollm2_135m_q8_lm8.bin` | `Q8_G32` | `Q8_G32` | `139.41 MiB` | `0x00000000..0x08b6a000` |
| `rtl_weights/smollm2_135m_q4_lm8.bin` | `Q4_G32` | `Q8_G32` | `88.79 MiB` | `0x00000000..0x058ca000` |
| `rtl_weights/tokenizer.json` | — | — | HF JSON | Copied alongside `.bin` |

## 2. 256 MiB DDR3L Memory Map (`0x0000_0000 .. 0x0FFF_FFFF`)

All weight tensors and norm vectors are padded to 4 KB (`0x1000`) boundaries for full-length burst streaming in [ddr3_axi_dma.sv](file:///C:/Users/Kaito/MiniTaalas/rtl/ddr3_axi_dma.sv).

| Region | Address Range | Contents |
| --- | --- | --- |
| Descriptor Header | `0x0000_0000 .. 0x0000_0FFF` | 4 KB block containing 242 active 128-bit descriptor beats |
| Norm Gammas & Weights | `0x0000_1000 ..` | Final RMSNorm gamma (`INT16`), 30 layer blocks (`q/k/v/o/gate/up/down` + `gn1/gn2`), and tied embedding / LM head matrix |
| GQA KV Cache (`KV_BASE`) | `0x0C00_0000 .. 0x0ED0_0000` | 45.0 MiB capacity (`N_LAYERS=30`, `N_KV_HEADS=3`, `2` K/V banks, `2048` positions, `128 B` / 8 beats per head-position) |

KV cache addressing per `[layer, kv_head, is_v, pos]` (`slot = layer * 3 + kv_head`, `0..89`):

```text
addr = 0x0C00_0000 + {2'd0, slot[6:0], is_v, pos[10:0], 7'd0}
```

## 3. Descriptor Header Layout (`ADDR_HEADER = 0x0000_0000`)

The 242 active 128-bit beats are packed little-endian and loaded into `desc_ram` at the start of each step:

- **Beat 0 (`<IIHBB` at offset `0`):**
  - `[31:0]`: Magic `0x4D543133` (`"MT13"`)
  - `[59:32]`: `addr_final_gam` (28-bit byte address of `model.norm.weight` in `Q7.8`)
  - `[79:64]`: `lm_wm` (`u16` mantissa for global tied embedding/LM base scale)
  - `[85:80]`: `lm_wr` (`u8`, 6-bit right shift for global tied embedding/LM base scale)
  - `[88]`: `lm_mode_q8` (`1` for `Q8_G32`, `0` for `Q4_G32`)
- **Beat 1 (`<IIH` at offset `16`):**
  - `[27:0]`: `addr_lm` (base address of tied embedding / LM head matrix)
  - `[55:32]`: `lm_total_beats` (`49152 * lm_row_beats`)
  - `[79:64]`: `lm_row_beats` (`39` for `Q8_G32`, `21` for `Q4_G32`)
- **Beats `2 .. 241` (`<QQ`, `8` beats per layer for `layer = 0 .. 29`):**
  - Per layer `l`, sub-beats `0..6` encode `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` in the low 64 bits (`pack_desc_u64`):
    - `[27:0]`: matrix byte address
    - `[43:28]`: global matrix scale mantissa (`wm`, `u16`)
    - `[49:44]`: global matrix scale right shift (`wr`, `u6`)
    - `[50]`: `mode_q8` (`1` = `Q8_G32`, `0` = `Q4_G32`)
  - Sub-beat `7` encodes RMSNorm gamma addresses:
    - `[27:0]`: `addr_gn1` (`input_layernorm.weight`, `576 x INT16` `Q7.8`)
    - `[59:32]`: `addr_gn2` (`post_attention_layernorm.weight`, `576 x INT16` `Q7.8`)

## 4. Tile Encoding (`Q4_G32` and `Q8_G32`, `K = 192` per tile)

Every matrix row (`K` elements, `K % 192 == 0`) is divided into `K / 192` tiles of `6` group-of-32 blocks (`6 * 32 = 192`):

1. **Scale Beat (Beat `0` of each tile, 128 bits):**
   - Low 96 bits store `6` unsigned 16-bit group scales (`u16[0..5]`), upper 32 bits zero-padded:
     - `[11:0]`: unsigned mantissa `umant` (`[0..4095]`)
     - `[15:12]`: right shift `rshift` (`[0..15]`), reconstructing `s_group = w_base * umant * 2^(-rshift)` with `w_base = wm * 2^(-wr)`.
2. **Weight Payload Beats:**
   - **`Q4_G32` (`7` beats/tile total):** `6` beats (`96` bytes). Each 128-bit beat holds one 32-element group packed as 32 two's-complement 4-bit nibbles (`lo = elem[2i]`, `hi = elem[2i+1]`).
   - **`Q8_G32` (`13` beats/tile total):** `12` beats (`192` bytes). Each group spans 2 consecutive 128-bit beats of 16 signed `INT8` weights.

## 5. Fixed-Point Dataflow Formats

- **Residual stream (`res_buf`):** Signed `INT32` in `Q19.12` (`1.0 = 4096`).
- **RMSNorm gammas (`gamma_buf`):** Signed `INT16` in `Q7.8` (`1.0 = 256`).
- **Projections (`Q, K, V, gate, up`) & KV Cache:** Signed `INT16` in `Q7.8` (saturated to `[-32767, 32767]`).
- **SwiGLU intermediate (`swiglu_buf`):** Signed `INT24` in `Q15.8` (`1.0 = 256`, saturated to `+/-8,388,607`).
- **Dynamic activations:** Per-vector absmax `M_x` (`uint24`) + bias-free symmetrically rounded `INT8` in `[-127, 127]`.

## 6. Commands

Export and evaluate locally:

```bash
python3 python/export_smollm2_q4.py --eval --w-bits 8 --lm-bits 8 --prompt "The capital of France is" --tokens 16
python3 python/export_smollm2_q4.py --export --w-bits 8 --lm-bits 8 --out-dir rtl_weights
python3 python/export_smollm2_q4.py --export --w-bits 4 --lm-bits 8 --out-dir rtl_weights
```

Upload to Arty A7-100T DDR3L and run generation (with `12 Mbps` auto-negotiation):

```bash
python python/ddr3_host.py --port COM4 upload rtl_weights/smollm2_135m_q8_lm8.bin --addr 0
python python/ddr3_host.py --port COM4 generate --prompt "The capital of France is" --tokens 32 --tokenizer rtl_weights/tokenizer.json
```
