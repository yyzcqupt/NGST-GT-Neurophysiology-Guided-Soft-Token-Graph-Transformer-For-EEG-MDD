# TDBRAIN Prior Export

- Source `.pt`: `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\data\TDBRAIN\processed\tdbrain_5band.pt`
- Channels: `26`
- Tokens: `6`
- `lambda_m`: `2.0`
- `P` shape: `26 x 6`
- `M_anat` shape: `26 x 6`

## Token Names

- T0: `Left-Frontal`
- T1: `Right-Frontal`
- T2: `Central`
- T3: `Temporal`
- T4: `Parietal`
- T5: `Occipital`

## Channel Order

`Fp1`, `Fp2`, `F7`, `F3`, `Fz`, `F4`, `F8`, `FC3`, `FCz`, `FC4`, `T7`, `C3`, `Cz`, `C4`, `T8`, `CP3`, `CPz`, `CP4`, `P7`, `P3`, `Pz`, `P4`, `P8`, `O1`, `Oz`, `O2`

## Coords Preview

| channel | x | y | z |
| --- | --- | --- | --- |
| Fp1 | -0.029437 | 0.083917 | -0.006990 |
| Fp2 | 0.029872 | 0.084896 | -0.007080 |
| F7 | -0.070263 | 0.042474 | -0.011420 |
| F3 | -0.050244 | 0.053111 | 0.042192 |
| Fz | 0.000312 | 0.058512 | 0.066462 |
| F4 | 0.051836 | 0.054305 | 0.040814 |
| F8 | 0.073043 | 0.044422 | -0.012000 |
| FC3 | -0.060182 | 0.022716 | 0.055544 |
| FCz | 0.000376 | 0.027390 | 0.088668 |
| FC4 | 0.062293 | 0.023723 | 0.055630 |

## P Matrix

| channel | Left-Frontal | Right-Frontal | Central | Temporal | Parietal | Occipital | P_nonzero_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fp1 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Left-Frontal |
| Fp2 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Right-Frontal |
| F7 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Left-Frontal |
| F3 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Left-Frontal |
| Fz | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | Central |
| F4 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Right-Frontal |
| F8 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Right-Frontal |
| FC3 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Left-Frontal |
| FCz | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | Central |
| FC4 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Right-Frontal |
| T7 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | Temporal |
| C3 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | Central |
| Cz | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | Central |
| C4 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | Central |
| T8 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | Temporal |
| CP3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | Parietal |
| CPz | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | Parietal |
| CP4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | Parietal |
| P7 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | Temporal |
| P3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | Parietal |
| Pz | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | Parietal |
| P4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | Parietal |
| P8 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | Temporal |
| O1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | Occipital |
| Oz | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | Occipital |
| O2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | Occipital |

## M_anat Matrix

| channel | Left-Frontal | Right-Frontal | Central | Temporal | Parietal | Occipital | M_anat_nonzero_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fp1 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | Right-Frontal|Central|Temporal|Parietal|Occipital |
| Fp2 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | Left-Frontal|Central|Temporal|Parietal|Occipital |
| F7 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | Right-Frontal|Central|Temporal|Parietal|Occipital |
| F3 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | Right-Frontal|Central|Temporal|Parietal|Occipital |
| Fz | -2.000000 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | Left-Frontal|Right-Frontal|Temporal|Parietal|Occipital |
| F4 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | Left-Frontal|Central|Temporal|Parietal|Occipital |
| F8 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | Left-Frontal|Central|Temporal|Parietal|Occipital |
| FC3 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | Right-Frontal|Central|Temporal|Parietal|Occipital |
| FCz | -2.000000 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | Left-Frontal|Right-Frontal|Temporal|Parietal|Occipital |
| FC4 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | Left-Frontal|Central|Temporal|Parietal|Occipital |
| T7 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | Left-Frontal|Right-Frontal|Central|Parietal|Occipital |
| C3 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | Left-Frontal|Right-Frontal|Temporal|Parietal|Occipital |
| Cz | -2.000000 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | Left-Frontal|Right-Frontal|Temporal|Parietal|Occipital |
| C4 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | -2.000000 | Left-Frontal|Right-Frontal|Temporal|Parietal|Occipital |
| T8 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | Left-Frontal|Right-Frontal|Central|Parietal|Occipital |
| CP3 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | Left-Frontal|Right-Frontal|Central|Temporal|Occipital |
| CPz | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | Left-Frontal|Right-Frontal|Central|Temporal|Occipital |
| CP4 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | Left-Frontal|Right-Frontal|Central|Temporal|Occipital |
| P7 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | Left-Frontal|Right-Frontal|Central|Parietal|Occipital |
| P3 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | Left-Frontal|Right-Frontal|Central|Temporal|Occipital |
| Pz | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | Left-Frontal|Right-Frontal|Central|Temporal|Occipital |
| P4 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | Left-Frontal|Right-Frontal|Central|Temporal|Occipital |
| P8 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | -2.000000 | -2.000000 | Left-Frontal|Right-Frontal|Central|Parietal|Occipital |
| O1 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | Left-Frontal|Right-Frontal|Central|Temporal|Parietal |
| Oz | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | Left-Frontal|Right-Frontal|Central|Temporal|Parietal |
| O2 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -2.000000 | -0.000000 | Left-Frontal|Right-Frontal|Central|Temporal|Parietal |
