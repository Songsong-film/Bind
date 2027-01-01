/* nr_kargs.h - kernel argument block shared by host code and all GPU languages (plain C, ASCII only) */
#ifndef NR_KARGS_H
#define NR_KARGS_H
typedef struct { int i[64]; float f[184]; } KArgs;   /* 992 bytes: stays under the 1024-byte minimum OpenCL kernel parameter size */

/* per-frame statistics layout (floats): one sample row = sums of d, d^2 (3+3) + two patch-distance histograms; the per-frame info table follows the rows */
#define NR_MAXNB 24   /* most neighbour frames (2 x kMaxR) */
#define NR_HBINS 16
#define NR_STATROW (6 + 5 * NR_HBINS)   /* + own high-pass energy histograms of the centre and of the frame + the guide distance after motion alignment */
#define NR_INFO_STRIDE 8    /* info[f*8]: 0 = frame unused, else noise-scale of the raw patch distance (>= 1); +1..3 flicker offsets; +4 noise-scale of the guide distance; +5 weight factor from the frame's own noise level; +6 its noise power relative to the centre (centre row +5: median of these over all frames); +7 moving fraction (guide distance at the zero vector far beyond noise) */

/* integer slots */
#define I_W 0        /* launch grid width / height (set by backend) */
#define I_H 1
#define I_EW 2       /* extended tile size */
#define I_EH 3
#define I_GX0 4      /* origin used by kernel (global image coords) */
#define I_GY0 5
#define I_MODE 6     /* 0: as-is, 1: linear (variance stabilizing transform) */
#define I_A 7        /* plane-group base offsets (floats) inside arena; group = 3 planes of EW*EH */
#define I_B 8
#define I_C 9
#define I_G 10       /* single plane offsets */
#define I_M 11
#define I_NB 12      /* first neighbour slot group */
#define I_NN 13      /* number of neighbour slots */
#define I_INFO 14    /* frame info table offset: NR_INFO_STRIDE floats per frame (use/scale, fo0, fo1, fo2, guide scale) */
#define I_SEARCH 15
#define I_STEP 16
#define I_RAD 17
#define I_FIRST 18
#define I_NOOVER 19
#define I_OX 20
#define I_OY 21
#define I_VIEW 22
#define I_HASB 23
#define I_STRIDE 24
#define I_COLS 25
#define I_ROWS 26
#define I_STAT 27
#define I_REPEAT 28
#define I_TGD 29     /* temporal guide planes (blurred luma, 1 plane per frame, centre first), 0 = off */
#define I_MVB 30     /* backward fine motion vectors (neighbour -> centre), all neighbours: n*BW*BH*2; 0 = forward-backward check off */
#define I_MVP 31     /* predicted (default) vector per block, all neighbours: n*BW*BH*2 (k_mvpred) */
#define I_SRC_C 32   /* center image: x1,y1,x2,y2,rowBytes (32..36) */
#define I_SRC_F 37   /* frame image (37..41) */
#define I_DST 42     /* destination image (42..46) */
#define I_DS 47      /* 1/4-res luma planes base */
#define I_DSW 48
#define I_DSH 49
#define I_MVC 50     /* coarse motion vectors (2 floats per block) */
#define I_CBW 51
#define I_CBH 52
#define I_MVF 53     /* fine motion vectors, all neighbours: n*BW*BH*2 */
#define I_BW 54
#define I_BH 55
#define I_NBIDX 56
#define I_MRC 57     /* coarse search radius (1/4-res px) */
#define I_NCH 58     /* channels processed by k_blur (0 = 3) */
#define I_S 59       /* structure significance plane */
#define I_L 60       /* luma plane used for brightness-dependent noise scale */
#define I_ME 61      /* 1 = use motion vectors in temporal filter */
#define I_MFR 62     /* fine search radius */
#define I_GUIDE 63   /* NLM guide plane (blurred luma of the NLM input), 0 = none */

/* float slots */
#define F_INV 0      /* 1/sigma0^2 per channel (3) */
#define F_T0 3       /* shrink threshold per channel (3) */
#define F_AMT 6      /* shrink amount per channel (3) */
#define F_SH 9       /* sharpen per channel (3) */
#define F_MIX 12     /* mix per channel (3) */
#define F_INVTAU 15
#define F_LF 16
#define F_AMOUNT 17
#define F_PEN 18
#define F_DTHR 19
#define F_DCONS 20
#define F_DAMT 21
#define F_SIGY 22
#define F_FFLICK 23
#define F_CURVE 24   /* 8-point brightness-dependent noise scale (24..31) */
#define F_SU 32      /* noise unit of the level-2 luma gradient */
#define F_DETAIL 33  /* preserve-detail strength 0..1 */
#define F_MEBIAS 34  /* motion estimation zero-vector bias */
#define F_NLMH 35    /* NLM weight sharpness (1/tau) */
#define F_TD0 36     /* temporal: expected patch distance for pure noise (calibrated from the noise profile) */
#define F_TSKIP 37   /* temporal: distance above which the motion search runs */
#define F_TSD 38     /* temporal: std of the pure-noise patch distance */
#define F_MEZERO 39  /* motion estimation: extra cost of any non-zero vector (keeps noise from inventing motion in static areas) */
#define F_CURVEC 40  /* 8-point brightness-dependent noise scale of the chroma channels (40..47); luma's is F_CURVE */
#define F_LOFS 55     /* launch offset (NR_OFS): first grid cell in x + 4096 * first grid cell in y, so a stage computes only the part of the tile the output needs */
#define F_TWD0 48    /* temporal: tolerated wide guide distance (nr_distWide: pure-noise mean + ofs * sd) */
#define F_TWINVT 49  /* temporal: 1 / weight falloff of the wide guide distance, 0 = check off */
#define F_TCD0 50    /* temporal: tolerated 3x3 patch distance of one chroma channel (pure noise = 2) */
#define F_TCINV 51   /* temporal: 1 / weight falloff of that distance, 0 = chroma check off */
#define F_TCMV 52    /* temporal: an offset above this (px) counts as motion: the chroma check runs only where the picture moves */
#define F_NCT 53     /* NLM: tolerated chroma difference (sum of both channels, residual noise variances) */
#define F_NCW 54     /* NLM: weight sharpness of that difference, 0 = chroma check off */
#define F_GH 56      /* NLM guide: weight sharpness */
#define F_W2GATE 57  /* 2nd pass: structure-gate protection 0..1 */
#define F_W2K 58     /* 2nd pass: noise-power multiplier in the oracle Wiener gain */
#define F_TGD0 59    /* temporal guide: tolerated guide patch distance (pure-noise mean + ofs * sd) */
#define F_TGSKIP 60  /* temporal guide: zero-offset guide distance above which the motion search runs */
#define F_TGINVT 61  /* temporal guide: 1 / weight falloff of the guide distance */
#define F_TGBIAS 62  /* temporal guide: a searched offset must beat the zero offset by this much */
#define F_TGNW 63    /* temporal guide: scale of the noisy-patch falloff (1 = unchanged, < 1 = looser) */
#define F_TQ 64      /* temporal: 25th percentile of the pure-noise patch distance (model) */
#define F_TGQ 65     /* temporal guide: 25th percentile of the pure-noise guide patch distance (model) */
#define F_MVSKIP 67  /* temporal: > 0 = run the offset search wherever a block vector is non-zero, even if the zero-offset distance looks like noise */
#define F_SCMAX 66   /* temporal: upper bound of the measured noise-scale (0 = measurement off) */
#define F_FBTOL 68   /* forward-backward check: tolerated |v_fwd + v_bwd| (px, max norm) */
#define F_DCTK 69    /* DCT Wiener: noise-power multiplier in the gain P^2 / (P^2 + k*beta^2*sigma^2) */
#define F_DCTB 70    /* DCT Wiener: partial noise return beta: input = pilot + beta * (temporal result - pilot) */
#define F_DCTLOW 71  /* DCT Wiener: coefficients with u + v < this are taken from the pilot (coarse bands stay with the wavelets) */
#define F_DCTS 72    /* DCT Wiener: noise std of each 8x8 DCT coefficient, 3 channels x 36 (symmetric (u,v), u <= v), 72..179 */
#define F_ND0 F_DCTS  /* k_nlm: expected patch distance per search ring 1..8 (8 floats; the DCT tables are k_dctw's only) */
#define F_GD0 (F_DCTS + 8) /* k_nlm guide: expected squared guide difference per ring 1..8, normalised like F_ND0 */
#define F_DCTR 180   /* DCT Wiener: expected residual noise power of the pilot (fraction of s_k^2), subtracted from P_k^2 before the gain */
#define F_DCTRG 181   /* DCT Wiener: structure gate (block mean of I_M) x this lowers the pilot-noise subtraction (F_DCTR, F_DCTRA) */
#define F_DCTRA 182  /* DCT Wiener: x the pilot residual noise fraction measured in the block, 1 - sum (T_k - P_k)^2 / sum s_k^2 (added to F_DCTR) */
#define F_FWDG F_DTHR  /* k_stats: the own-noise histograms take samples whose guide distance is below this (same content in both frames) */
#define I_TFAR I_OX  /* k_temporal: bit n set = neighbour slot n is a far frame (static only: default vector zero, no search) */
#define I_TFARP I_SRC_C /* k_temporal: 12 ints (32..43), 15 bits per neighbour slot n: reference near slot | dt << 5 | reference dt << 10 (far frames). I_DS/I_DSW/I_DSH: 1/4-res luma planes, 0 = none */
#define I_TFARREF (I_DST + 2) /* k_temporal: 2 ints (44, 45): slots of the reference near frames before / after the centre, -1 = none */
#define F_TFARR F_DCONS /* k_temporal: a far frame is used where its 1/4-res 3x3 distance along the extrapolated offset is below this x that of its reference near frame */
#define F_TFARS F_DAMT /* k_temporal: > 0 = far frames only on static pixels: moving fraction of the reference frame pair (info +7) at most this, reference offset zero, no agreed block motion within 2 blocks */
#define I_LT I_STAT     /* k_temporal: light-change offset fields (k_light), n*BW*BH*4 floats, 0 = none */
#define F_LTT F_T0      /* k_light: offsets below this are noise (3) */
#define F_LTDT F_DCTS   /* k_light: frame distance of each neighbour (24) */
#define I_FL I_ROWS     /* k_temporal: smooth sub-pixel flow fields (k_flow), n*BW*BH*4 floats, 0 = none */
#define I_FX1 I_GX0     /* k_flow, k_light (I_FIRST = 0): picture bounds in tile pixels */
#define I_FY1 I_GY0
#define I_FX2 I_STEP
#define I_FY2 I_ROWS
#define F_FLMIN F_SCMAX /* k_temporal: flows this close to a whole pixel are used as such */
#define F_FLIV F_INV    /* k_flow (I_FIRST = 0): 1 / plane noise variance of a frame difference */
#define F_FLLAM F_AMOUNT /* k_flow (I_FIRST = 1): pull towards the neighbours' flow. Shares its slot with F_MPS (I_FIRST = 2) */
#define F_FLSTEP F_TGD0 /* k_flow (I_FIRST = 1): largest change per round (px) */
#define F_FLSIG F_TD0   /* k_flow (I_FIRST = 3): least significant error reduction, in noise variances */
#define F_MVGZ F_LF    /* k_mvpred (I_FIRST = 7): clearly-preferring blocks must outnumber zero-preferring ones this many times */
#define F_MVGSH F_DTHR /* k_mvpred (I_FIRST = 4): a dominant motion is valid when its luma difference variance is below this x that of zero */
#define NR_MVG_NC 64    /* k_mvpred dominant tile motion: most candidates */
#define NR_MVG_DSR 16   /* 1/4-res whole-image search radius (mode 5) */
#define NR_MVG_T 3.0f   /* block preference test (mode 6): margin in noise spreads */
#define NR_MVG_CH 64    /* row chunks (threads per candidate) */
#define NR_MVG_ST 4     /* sample step (px) */
#define NR_MVG_TOP 8    /* Misra-Gries counters */
#define NR_MVG_SCR (1 + NR_MVG_NC * 2 + NR_MVG_NC * NR_MVG_CH * 3)   /* scratch floats (modes 2-4), then 4 more for modes 6-7 */
#define NR_MVG_SCR5 ((2 * NR_MVG_DSR + 1) * (2 * NR_MVG_DSR + 1) * 3)   /* scratch floats (mode 5) */
/* fine motion (k_dense and its use in k_temporal): every frame denoised by itself first, then a vector per 4x4 cell */
#define I_PR I_B          /* k_temporal: denoised frames (3 planes per frame, centre first), 0 = off */
#define I_DV I_S          /* k_temporal: vectors, all neighbours: n * cells * 2 */
#define I_WM I_CBW         /* k_temporal: cell means of the guide planes for the wide check (k_ds, I_FIRST = 1), one plane per frame, centre first: the first I_WMN planes here, the rest at I_WM2. I_WMN = 0: off */
#define I_WM2 I_CBH
#define I_WMN I_MRC
#define I_AINB I_MFR      /* k_temporal: 2 plane groups that receive the samples taken from the nearest frames before / after the centre (aligned, before weighting), 0 = off. k_ai: the same planes */
#define I_AINBS I_NBIDX   /* k_temporal: their slots, (before + 1) | (after + 1) << 8, 0 = no such frame */
#define NR_AINB_NONE 1.0e8f /* in the first plane: no sample at this pixel */
#define F_DVT F_T0        /* k_temporal: weight = 1 / (1 + mismatch / F_DVT)^2, mismatch in noise variances */
#define F_DVF (F_T0 + 1)  /* k_temporal: mismatch taken for what is left of the noise */
#define NR_DVC 4          /* cell size (px) */
/* region match (k_dense, I_FIRST = 2..5) */
#define I_MM I_COLS       /* k_temporal: weight of each neighbour per cell, n * cells, 0 = off */
#define NR_MMR 4          /* region radius (cells) */
#define F_MMTOL F_T0      /* tolerated misalignment (px) */
#define F_MMCAP (F_T0 + 1) /* largest mismatch one cell counts for (noise units) */
#define F_MMOFS (F_T0 + 2) /* mismatch (1 = pure noise) up to which the frame keeps its full weight */
#define F_MMINV F_AMT     /* 1 / weight falloff */
#define NR_NLW 4          /* k_nlm: pixels filtered by one thread */
#define F_FWG 183    /* k_statfin: exponent of the per-frame noise weight (relative noise power of the frame vs the centre)^-F_FWG; 0 = equal weights */
/* k_finish, noise view (I_VIEW 4..7 = Y / Cr / Cb / Y|Cr|Cb panels): slots the earlier stages use for other things */
#define I_MPRED I_RAD     /* k_mec: arena offset of the predicted coarse vectors (2 floats per block), 0 = none */
#define I_MCAP I_STEP     /* k_mec: largest total coarse vector (1/4-res px) when a prediction is used */
#define F_MPS F_AMOUNT    /* k_mec: factor applied to the predicted vectors */
#define I_NVSRC I_FIRST   /* 0 = input frame, 1 = result after NR */
#define I_NVPW I_STEP     /* panels: width of the first two panels (output px). The third takes the rest */
#define I_NVX0 I_SEARCH   /* panels: left edge of the source strip (image coords) */
#define I_NVLBL I_RAD     /* label pixel size (0 = no label) */
#define F_NVG F_INV       /* display gain per channel (Y, Cr, Cb): contrast / noise sigma of that channel (3) */
#define NR_NVR 8          /* local mean window: 9 x 9 samples, 2 px apart (+-8 px) */
/* compression block deblocking (k_dbstat / k_dbfin / k_deblock): slots the other stages use for other things */
#define I_DBINFO I_INFO   /* grid table (NR_DBINFO floats): per axis (x then y) valid, period, phase, gain c1, gain c2 */
#define I_DBNB I_ROWS     /* k_dbstat / k_dbfin: number of bands per axis */
#define F_DBSIG F_T0      /* noise std of Y, c1, c2 (working space, profile totals) (3) */
#define F_DBKY F_LF       /* luma gate: a segment luma step above this x sigma_Y is real structure */
#define F_DBKC F_AMOUNT   /* chroma gate: a segment chroma step above this x sigma_C is a real colour edge */
#define F_DBGS F_PEN      /* scale of the measured grid gain */
#define NR_DBROW 48       /* k_dbstat output per band: sum of gated step^2 of c1 (16 phases), c2 (16), count (16) */
#define NR_DBINFO 10
#define NR_DCT_TRI(u, v) ((u) <= (v) ? (u) * 8 - ((u) * ((u) - 1)) / 2 + (v) - (u) : (v) * 8 - ((v) * ((v) - 1)) / 2 + (u) - (v))

#define NR_STRUN 64        /* k_stats: px per run of samples that share one shift, and the samples in it (even) */
#define NR_STATRUN(stride) (NR_STRUN / (stride) < 2 ? 2 : (NR_STRUN / (stride) > 32 ? 32 : (NR_STRUN / (stride)) & ~1))
/* AI refinement (k_ai): a small U-Net corrects the classic result. Weights and layer table: src/nr_ai_weights.h (host), uploaded to the arena.
   Slots the other stages use for other things. Strip buffers of level l are (I_AISW x I_AISH) = (strip width x strip rows) >> l; the strip starts at tile row I_OY.
   Tile origins lie on a 32 px grid of the image, so the 4 px grid of the network is the same for every tile and render region. */
#define NR_AI_G 24        /* output channels computed by one work item; every layer has a multiple of NR_AI_G channels (one launch row block per group) */
#define NR_AI_NF 20       /* input features */
#define NR_AI_PAD 32      /* strip rows (multiple of 4) next to a strip edge that are not used: the receptive radius of the network is 31 px */
#define NR_AI_R 34        /* halo: network 31 + the 5x5 box of the features 2 + 1 */
#define NR_AI_STRIP 256   /* strip rows at full resolution */
#define I_AIW I_M         /* arena offset of this layer's weights: per output group [cin][taps][NR_AI_G] then bias[NR_AI_G] */
#define I_AICIN I_RAD     /* input channels of this layer */
#define I_AICOUT I_NCH    /* output planes written by this layer */
#define I_AIRELU I_HASB
#define I_AIIN I_L        /* strip input planes */
#define I_AIOUT I_G       /* strip output planes (features in mode 1, the correction plane group in mode 3) */
#define I_AISKIP I_B      /* mode 5: skip planes added before the ReLU */
#define I_AISW I_DSW      /* strip width / rows of the output level (mode 3: of the input) */
#define I_AISH I_DSH
#define I_AIY0 I_OY        /* conv layers: first output row computed, and how many rows (rows later layers do not read are skipped) */
#define I_AIYN I_OX
#define I_AIT I_L         /* mode 1: result of the temporal filter before the spatial stages (3 planes) */
#define I_AIGN I_S        /* mode 1: noise gain of the temporal filter (std after / before) */
#define F_AIS0 F_T0       /* noise std of Y, c1, c2 (profile totals) (3) */
#define F_AIAMT F_AMOUNT  /* strength of the correction 0..1 */

/* kernel ids (order must match name tables) */
enum { K_LOAD = 0, K_STATS, K_STATFIN, K_DUST, K_DS, K_MEC, K_MEF, K_TEMPORAL, K_BLUR, K_SUB, K_SHRINK, K_STRUCT, K_NLM, K_FINISH, K_WIEN2, K_MVPRED, K_DCTW, K_DBSTAT, K_DBFIN, K_DEBLOCK, K_AI, K_LIGHT, K_FLOW, K_DENSE, K_COUNT };
#endif
