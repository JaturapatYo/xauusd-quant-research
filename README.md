# งานวิจัยเชิงปริมาณและโครงสร้างตลาดทองคำ (XAU/USD Quantitative Research)

โปรเจกต์นี้เป็นคลังโค้ดวิจัยเชิงปริมาณแบบออฟไลน์สำหรับศึกษาข้อมูลอนุกรมเวลาของทองคำ (`XAU/USD`) และสินทรัพย์หลักบางส่วน โดยโฟกัสที่ 3 เรื่องหลัก คือ การสร้างตัวประมาณค่าทางเศรษฐมิติและสถิติที่ไม่มี look-ahead bias, การทำ Feature Engineering และ Validation สำหรับ Financial Machine Learning, และการทดสอบสมมติฐานด้วยตัวจำลองแบบทีละแท่งที่คิดต้นทุนซื้อขายจริง (สเปรด, สลิปเพจ, และสวอปข้ามคืน)

ทุกโมดูลในรีโปนี้เป็นโค้ดวิจัยออฟไลน์และ unit tests เท่านั้น ไม่ได้รวมไฟล์ข้อมูลราคาดิบของโบรกเกอร์หรือระบบส่งคำสั่งซื้อขายจริง

## สรุปผลการทดลองบนข้อมูล Out-of-Sample

ตารางด้านล่างรวบรวมผลทดลองจริงจากไฟล์ผลลัพธ์ในโฟลเดอร์ `data/` และ `models/` โดยรวมทั้งการทดลองที่ให้ผลบวกและการทดลองที่ถูกปัดตกตามเกณฑ์ทางสถิติที่ตั้งไว้ล่วงหน้า

| การทดลอง | ช่วงทดสอบ Out-of-Sample | วิธีที่ใช้ | ตัวชี้วัดหลัก (Holdout) | ผลสรุปตามเกณฑ์ |
| :--- | :--- | :--- | :--- | :--- |
| `S6` (`DONCHIAN_100_50`) | 2023-01-01 ถึง 2026-10-16 (979 วัน) | Daily Trend-Following + Volatility Targeting | Sharpe `1.12`, CAGR `7.41%`, Max DD `-7.46%` (Buy & Hold Max DD `-26.61%`), DSR `0.934`, Rolling 12M บวก `90.4%` | ไม่ผ่านเกณฑ์ที่ล็อกไว้ล่วงหน้า (`Sharpe > 1.15`, `DSR >= 0.95`) จึงบันทึกเป็น `passed_all: false` |
| `walk_forward_v2` + `diagnose_v2` | ข้อมูล M15 หลัง 2025-01-21 (1,635 เทรด) | LightGBM Purged Walk-Forward CV (4 folds, embargo 96 แท่ง) | Sharpe `0.07`, PF `1.005`, `p_boot = 0.4567`, Spearman IC Long `0.0111` / Short `0.0287`, ต้นทุนสเปรดเฉลี่ย `0.0287 R` | ปัดตก สัญญาณบน M15 มีค่า IC น้อยเกินกว่าจะชดเชยต้นทุนสเปรดได้ |
| `B21` (Stage 4 Blind Vault) | 2026-01-08 ถึง 2026-11-23 (206 เทรด) | Multi-Timeframe Scale-Free Features (39 ตัวแปร) + Pure-Ridge Meta-Sizing | Sharpe `0.96`, Max DD `-6.52%`, PF `1.798`, Calmar `1.33`, ชนะโมเดลไม่ถ่วงน้ำหนักและ `S6` | ถูก `REJECT` เพราะยังไม่ผ่านด่าน `DSR >= 0.95` และ `Block-Bootstrap p < 0.05` |
| `fast_gold_m5_m15` | ทดสอบกฎความถี่สูง 216 รูปแบบ | M5/M15 Rule-Based Sweep & Momentum | ผ่านเกณฑ์ Profit Factor และ Out-of-Sample `0 / 216` รูปแบบ | ปัดตกทั้งหมด กฎความถี่สูงแบบไม่กรองสภาวะตลาดแพ้ต้นทุน |
| `T11_OSLER25_YZ_MICRO` | Blind Holdout 2026 (`USD_RAW_15`, 44 เทรด) | Yang-Zhang Vol + BVC/VPIN + Osler `$25` Liquidity Pool | CAGR `26.40%`, Sharpe `1.25`, PF `1.491`, Max DD `-12.90%` (Train Sharpe `1.21`, Val Sharpe `1.12`), `p_boot = 0.0995` | ผลบน holdout สอดคล้องกับ train/val แต่จำนวนเทรด 44 ครั้งยังน้อย ต้องเก็บข้อมูลเพิ่ม |
| `P1_DUAL_GOLD_H1_GBPUSD_MR` | ทดสอบพอร์ตสองสินทรัพย์ (483 เทรด) | Gold H1 Trend + GBPUSD H4 Mean Reversion | CAGR `23.4%`, Sharpe `0.94`, PF `1.43`, Max DD `-37.5%`, `bootstrap p = 0.0088` | ได้ผลบวกมีนัยสำคัญทางสถิติ แต่ Drawdown สูง ต้องลดขนาดความเสี่ยงต่อพอร์ต |

ไฟล์ผลลัพธ์ต้นฉบับทั้งหมดอยู่ใน `data/research/`, `data/multi_asset/`, และ `models/validation_certificate.json`

## โมดูลหลักและแนวคิดทางคณิตศาสตร์ / Data Science

งานทั้งหมดถูกแยกเป็นโมดูลย่อยแทนการรวมไว้ในไฟล์เดียว เพื่อให้ทดสอบย้อนหลังและเช็คความถูกต้องทางคณิตศาสตร์แยกชิ้นได้

| โมดูล | เนื้อหาที่เขียนขึ้นเอง | เอกสารอ้างอิง |
| :--- | :--- | :--- |
| `core/quant_math/fractal_hurst.py` | Hurst Exponent แบบแก้ small-sample bias (Anis-Lloyd-Peters) และ Variance Ratio พร้อมค่า z-statistic แบบทนต่อ heteroskedasticity | Lo & MacKinlay (1988) |
| `core/quant_math/mean_reversion_ou.py` | ประมาณค่าพารามิเตอร์กระบวนการ Ornstein-Uhlenbeck จากส่วนเหลือของ Kalman Filter พร้อมคำนวณค่า half-life | Ornstein-Uhlenbeck process |
| `core/quant_math/volatility_garch.py` | แบบจำลอง GARCH(1,1) และตัวประมาณค่าความผันผวนจากแท่ง OHLC แบบ Yang-Zhang ที่ไม่ขึ้นกับ drift | Yang & Zhang (2000) |
| `core/quant_math/state_kalman.py`, `fractional_diff.py`, `scale_free_features.py`, `intermarket.py` | 2D Kinematic Kalman Filter, Fractional Differentiation (d ระหว่าง 0 ถึง 1) เพื่อคงหน่วยความจำของราคาให้ stationary, ฟีเจอร์แบบไร้มิติที่ไม่ขึ้นกับระดับราคาดอลลาร์, และสหสัมพันธ์ข้ามตลาด | López de Prado (2018) Ch. 5 |
| `core/ml_engine/blind_feature_engine.py`, `triple_barrier.py`, `drift_detector.py` | ระบบสร้างฟีเจอร์ 39 ตัวแบบ scale-free และ prefix-invariant (ผลต่างระดับ `0.000e+00`), Triple-Barrier labeling และ Meta-labeling, และการตรวจจับการเคลื่อนของข้อมูลด้วย Population Stability Index (PSI) | López de Prado (2018) Ch. 3 |
| `core/strategy_v5/t11_microstructure.py`, `research/sniper_v5_2/` | ตัวแทนโครงสร้างตลาดจากแท่งราคา ได้แก่ Bulk Volume Classification (BVC), Volume-Clock VPIN, การกระจุกตัวของสภาพคล่องที่ตัวเลขกลม, ORB+RVOL, และ Intraday Momentum | Easley, López de Prado & O'Hara (2012), Osler (2003, 2005), Zarattini et al. (2024), Gao et al. (2018) |
| `research/stats.py`, `research/walk_forward_v2.py`, `research/diagnose_v2.py` | Deflated Sharpe Ratio (DSR) ที่ปรับแก้จำนวนการทดลอง (multiple testing), Block Bootstrap, Purged Walk-Forward CV พร้อม embargo, และวิเคราะห์ Spearman Rank IC แยกก่อนและหลังหักสเปรด | Bailey & López de Prado (2014) |

## การคุม Look-Ahead Bias และความสมจริงในการจำลอง

ปัญหาที่พบบ่อยในงานวิจัยข้อมูลการเงินคือข้อมูลอนาคตแอบรั่วเข้ามาในฟีเจอร์และตัวจำลองที่มองโลกในแง่ดีเกินจริง โค้ดชุดนี้วางข้อบังคับไว้ 4 ส่วน

1. ทุกฟีเจอร์และสัญญาณที่แท่ง `t` ต้องคำนวณจากแท่งที่ปิดแล้วไม่เกิน `t` เท่านั้น และผ่านการทดสอบ prefix-invariance โดยตัดข้อมูลท้ายทิ้งแล้วเช็คว่าค่าที่แท่งสุดท้ายตรงกับตอนรันทั้งชุด
2. การรวมข้อมูลต่างกรอบเวลา (`H1`, `H4`, `D1`) ใช้ `pd.merge_asof` ย้อนหลังโดยอ้างอิงเวลาปิดแท่ง (`open_time + tf_delta`) และยืนยันจุดกลับตัว (swing pivot) ที่แท่ง `p + R` เท่านั้น
3. ตัวจำลอง (`research/simulator.py` และ `research/sniper_v5/backtest_engine.py`) เปิดสถานะอย่างเร็วที่สุดที่ราคาเปิดของแท่ง `t + 1` หากแท่งเดียวกันแตะทั้ง Stop-Loss และ Take-Profit จะบังคับให้ชน Stop-Loss ก่อนเสมอ ถ้าราคาเปิดกระโดดข้าม Stop-Loss จะคิดราคาปิดที่ราคาเปิดจริง และคำนวณสเปรด สลิปเพจ รวมถึงค่าสวอปวันพุธ 3 เท่า
4. แยกข้อมูลตามลำดับเวลาแบบมีช่วงคั่น (embargo) ระหว่าง Train, Validation, และ Blind Holdout เพื่อป้องกันการรั่วของข้อมูลจากสถานะที่ถือข้ามช่วงเวลา และรายงานผลทั้งตัวที่ผ่านและไม่ผ่านเกณฑ์

## โครงสร้างโฟลเดอร์

```text
.
├── core/
│   ├── quant_math/                # โมดูลคณิตศาสตร์การเงินและเศรษฐมิติ (Hurst, VR, O-U, GARCH, Yang-Zhang, Kalman, FracDiff)
│   ├── ml_engine/                 # Blind scale-free feature engine, Triple-Barrier labeling, PSI drift detector
│   ├── strategy_v3/               # กฎสัญญาณแนวโน้มรายวันและการปรับขนาดสถานะตามความผันผวน (Volatility Targeting)
│   └── strategy_v5/
│       └── t11_microstructure.py  # โมดูลโครงสร้างตลาด (Yang-Zhang + BVC/VPIN + Osler $25)
├── research/
│   ├── sniper_v5/                 # ตัวจำลองทีละแท่งและชุดทดสอบ ablation
│   ├── sniper_v5_1/               # งานทดลองความผันผวน โครงสร้างราคา และพอร์ตหลายสินทรัพย์
│   ├── sniper_v5_2/               # งานทดลองโครงสร้างตลาดตามงานวิจัย (Osler/VPIN, ORB/IMOM, Microstructure)
│   ├── walk_forward_v2.py         # LightGBM Purged Walk-Forward CV พร้อม embargo
│   ├── diagnose_v2.py             # แยกพลังทำนาย (Spearman IC) ออกจากต้นทุนสเปรด
│   └── *.py                       # ฟังก์ชันสถิติ (DSR, Bootstrap), v3 backtester, simulator, math checks
├── scripts/                       # สคริปต์รันผลเปรียบเทียบพอร์ตหลายสินทรัพย์และ stress test
├── data/                          # ไฟล์ JSON สรุปผลการทดลองและกราฟผลตอบแทน (ไม่รวมไฟล์ OHLCV ดิบ)
├── models/                        # ไฟล์ JSON เก็บพารามิเตอร์ที่ล็อกไว้และใบรับรองผลทดสอบ (ไม่มีไฟล์ binary .pkl)
├── tests/unit/                    # Unit tests 39 เคสสำหรับตรวจความถูกต้องทางคณิตศาสตร์และ zero look-ahead
├── requirements.txt               # แพ็กเกจ Python สำหรับงานคำนวณและ Machine Learning
└── LICENSE                        # MIT License
```

## การติดตั้งและรัน Unit Tests

ใช้ Python 3.10 ขึ้นไป (ทดสอบบน Python 3.12)

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

รันชุดทดสอบอัตโนมัติทั้งหมด 39 เคส (ไม่ต้องต่อ API หรือมีไฟล์ราคาดิบของโบรกเกอร์ เพราะเคสทดสอบใช้ข้อมูลสังเคราะห์ตรวจสอบคุณสมบัติทางคณิตศาสตร์และ zero look-ahead โดยตรง)

```bash
python -m unittest discover -s tests/unit -v
```

หากต้องการรันสคริปต์ backtest ย้อนหลังเต็มรูปแบบใน `research/` หรือ `scripts/` จะต้องเตรียมไฟล์ OHLCV แบบ CSV/CSV.GZ วางไว้ใน `data/` เอง เนื่องจากข้อมูลราคาดิบของโบรกเกอร์ไม่ได้ถูกอัปโหลดไว้ในรีโปนี้

## ขอบเขตการใช้งานและลิขสิทธิ์

โค้ดและผลทดลองทั้งหมดในรีโปนี้จัดทำขึ้นเพื่อการศึกษาและแสดงผลงานวิจัยเชิงปริมาณด้านการเงินและ Data Science ไม่ใช่คำแนะนำการลงทุนและไม่รับประกันผลตอบแทนในอนาคต

เผยแพร่ภายใต้สัญญาอนุญาต [MIT License](LICENSE)
