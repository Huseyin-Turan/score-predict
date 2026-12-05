# score-predict

**Türkçe** | [English](README.en.md)

Futbol maçlarının skor olasılıklarını tahmin eden, **Dixon-Coles** tabanlı bir Python modeli.
Bir maç için 1X2, alt/üst, karşılıklı gol ve kesin skor olasılıklarını üretir. Modelin
gerçekten işe yarayıp yaramadığını görmek için geçmiş maçlar üzerinde bahis
piyasasıyla karşılaştırmalı test (backtest) yapar.

Projeyle birlikte **Süper Lig (T1)** ve **Premier Lig (E0)** verisi gelir: 2015-16'dan
31 Ağustos 2026'ya kadar oynanan maçlar ve maç öncesi oranlar.

## Kurulum

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                               # 11 test
```

## Kullanım

```bash
score-predict predict T1 Galatasaray Fenerbahce     # tek maç tahmini (takım adının başı yeterli: "Fener")
score-predict ratings T1                            # takım güç sıralaması
score-predict backtest E0                           # 2020'den bugüne test + piyasa karşılaştırması
score-predict teams T1                              # son sezonun takım adları
score-predict predict E0 Arsenal Chelsea --date 2025-03-01   # geçmişteki bir tarih itibarıyla
score-predict backtest --csv benim_ligim.csv        # kendi verinle (football-data.co.uk biçimi olur)
```

Örnek çıktı:

```
Galatasaray - Fenerbahce   (veri: 31.08.2026 tarihine kadar)
Beklenen gol: 2.16 - 1.45

  1 (ev)     52.7%   adil oran 1.90
  X          22.6%   adil oran 4.43
  2 (dep)    24.7%   adil oran 4.05
  2.5 üst  70.0%   alt  30.0%
  KG var     68.8%   KG yok  31.2%
  En olası skorlar: 1-1 (9.4%), 2-1 (9.1%), 2-2 (6.6%), 3-1 (6.6%), 2-0 (6.3%)
```

Python içinden:

```python
from score_predict import DixonColes, load_league, summary

df = load_league("T1")
model = DixonColes().fit(df[df.date >= "2023-09-01"])
print(summary(model.predict("Besiktas", "Trabzonspor"))["1x2"])
print(model.ratings().head())
```

## Model

Her takımın bir **hücum** ve bir **savunma** parametresi vardır:

```
log λ = μ + ev_avantajı + hücum[ev sahibi] + savunma[deplasman]    ev sahibinin gol beklentisi
log ν = μ +               hücum[deplasman] + savunma[ev sahibi]    deplasmanın gol beklentisi
```

Goller Poisson dağılımından gelir. Bunun üzerine dört ek parça var:

| Parça | Ne işe yarar | Parametre |
|---|---|---|
| Maksimum olabilirlik | Tüm takım güçleri aynı anda tahmin edilir; kimle oynadığın hesaba katılır | — |
| Düşük skor düzeltmesi | 0-0, 1-0, 0-1, 1-1 olasılıklarını düzeltir (Dixon & Coles 1997) | `rho` (verilerden öğrenilir) |
| Zaman ağırlığı | Eski maçların etkisi üstel olarak azalır; 1 yıl önceki maç ≈ yarı ağırlıkta | `xi = 0.002` |
| Ortalamaya çekme | Az maçı olan takımların aşırı uç değerler almasını engeller | `l2 = 5` |
| Yeni takım önseli | Yeni yükselen takımlar ortalamaya değil "tipik yükselen takım" değerine çekilir | `newcomer_prior = (-0.2, 0.15)` |

Optimizasyon analitik gradyanla L-BFGS-B kullanır; bir lig için eğitim ~20 ms sürer.

`xi` ve `l2`, test döneminden **önceki** 2018-2020 maçlarında ayarlandı; böylece aşağıdaki
sonuçlar iyimser değil. Yeni takım önseli, yükselen takımların ilk sezon ortalamasından
geliyor (E0: hücum -0.26 / savunma +0.18; T1: -0.12 / +0.07). Bu değerler tüm sezonlardan
hesaplandığı için test dönemine çok küçük bir bilgi sızması var.

## Sonuçlar

Model 2020-07-01'den itibaren her hafta yalnızca o güne kadarki maçlarla yeniden eğitilip
sonraki haftanın maçlarını tahmin etti (`score-predict backtest`). Bütün değerler 1X2 içindir; log
loss, Brier ve RPS'de düşük olan daha iyidir. "Piyasa", maç öncesi oranlardan bahisçi marjı
çıkarılarak hesaplanan olasılıktır.

**Premier Lig (2 366 maç)**

| Model | Log loss | Brier | RPS | İsabet |
|---|---|---|---|---|
| Dixon-Coles | 0.9839 | 0.5856 | 0.2036 | 52.96% |
| Poisson (rho yok) | 0.9837 | 0.5855 | 0.2036 | 52.96% |
| Klasik oran yöntemi | 1.0217 | 0.6051 | 0.2127 | 51.73% |
| **Piyasa** | **0.9670** | **0.5744** | **0.1981** | **54.65%** |

**Süper Lig (2 185 maç)**

| Model | Log loss | Brier | RPS | İsabet |
|---|---|---|---|---|
| Dixon-Coles | 1.0043 | 0.6002 | 0.2050 | 51.12% |
| Poisson (rho yok) | 1.0055 | 0.6006 | 0.2051 | 51.17% |
| Klasik oran yöntemi | 1.0367 | 0.6161 | 0.2123 | 50.53% |
| **Piyasa** | **0.9793** | **0.5824** | **0.1972** | **53.18%** |

Sonuçlardan çıkanlar:

- Ortak tahmin + zaman ağırlığı + ortalamaya çekme, klasik oran yöntemine göre log loss'u
  her iki ligde de ~0.035 düşürüyor. İyileşmenin büyük kısmı buradan geliyor.
- `rho` düzeltmesi 1X2 tahminine neredeyse hiç katkı yapmıyor. Asıl etkisi kesin skor
  ve beraberlik olasılıklarında görülür.
- Piyasa hâlâ ~0.02 log loss önde. Bu beklenen bir durum: oranlar sakatlık, kadro,
  teknik direktör değişikliği gibi modelin görmediği bilgileri içeriyor. Yalnızca skor
  kullanan bir model piyasayı geçmez. Bu modeli bahis için kullanmak para kaybettirir.

## Proje yapısı

```
src/score_predict/
  data.py       veri okuma; football-data.co.uk biçimi + indirme fonksiyonu
  model.py      DixonColes, RatioPoisson (karşılaştırma tabanı), score_matrix
  markets.py    skor matrisinden 1X2 / alt-üst / KG / kesin skor
  backtest.py   walk-forward test, log loss / Brier / RPS, piyasa olasılıkları
  cli.py        `score-predict` komutu
tests/          pytest: gradyan kontrolü, simülasyonla parametre geri kazanımı,
                gelecekten bilgi sızmadığının testi, pazar tutarlılığı
data/           E0.csv, T1.csv
results/        backtest çıktıları
```

## Veri

`data/` içindeki dosyaların kaynağı, football-data.co.uk verilerini derleyen
[xgabora/Club-Football-Match-Data-2000-2025](https://github.com/xgabora/Club-Football-Match-Data-2000-2025)
veri setidir. Güncel veriyi doğrudan football-data.co.uk'den indirmek için:

```python
from score_predict.data import download_football_data
df = download_football_data("T1", 2026)   # 2026-27 Süper Lig, Bet365 oranlarıyla
```

## Sonraki adımlar

1. **Alt ligleri ekle (E1, T2):** Lig değiştiren takımlar ligleri birbirine bağlar.
   Böylece yükselen takımların gücü sabit bir önselle değil, gerçek veriyle tahmin edilir.
2. **xG verisi:** Gol yerine beklenen gol kullanmak tahminlerdeki gürültüyü ciddi ölçüde azaltır.
3. **Kalibrasyon grafiği:** Model %60 dediğinde gerçekten %60 mı tutuyor?
4. **Bivariate Poisson / negatif binom:** Golleri daha esnek modelleyen alternatifler.
5. **Bayesci sürüm (PyMC):** Sabit tahmin yerine belirsizlik aralıklarıyla güç değerleri.

## Kaynaklar

- Dixon, M. J. & Coles, S. G. (1997). *Modelling Association Football Scores and
  Inefficiencies in the Football Betting Market.* Applied Statistics 46(2).
- Maher, M. J. (1982). *Modelling association football scores.* Statistica Neerlandica 36(3).
- Constantinou, A. & Fenton, N. (2012). *Solving the problem of inadequate scoring rules
  for assessing probabilistic football forecast models.* (RPS ölçütü)

## Lisans

MIT
