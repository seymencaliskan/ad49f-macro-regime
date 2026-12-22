import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Macro Regime Asset Allocation: Analiz Notebook'u
**AD49F, Seymen Çalışkan ve Emre Çakır**

Bu notebook model kodunu **çalıştırmaz**. Sadece `scripts/` altındaki komutların ürettiği sonuçları (`results/`) okur ve grafiğe döker. Model `macroregime/` klasöründe durur. Bu ayrım bilinçli: sonuçların tek kaynağı scriptlerdir, notebook ise onları görselleştirir.

> **Bölüm 1–12 geliştirme (dev) dönemini gösterir: 2005–2016.** 2017–2025 out-of-sample (OOS) testi 8 Aralık 2026'da bir kez çalıştırıldı; sonuçları en alttaki Bölüm 13'te.

**Kısa sözlük**
- **Rejim:** Ekonominin "hava durumu". 0 = sakin, en yüksek numara = stres.
- **CAGR:** Yıllık bileşik getiri.
- **Vol (volatilite):** Getirilerin yıllık dalgalanması, yani risk.
- **Sharpe:** Nakitten fazla kazanılan getirinin volatiliteye oranı, yani "risk başına kazanç".
- **Sortino:** Sharpe'ın sadece aşağı yönlü dalgalanmayı sayan versiyonu.
- **Max DD (maksimum drawdown):** Zirveden dibe en büyük düşüş.
- **Calmar:** CAGR / |Max DD|.
- **Turnover:** Bir yılda portföyün ne kadarının alınıp satıldığı. 1.0, portföyün tamamının bir kez el değiştirmesi demek.
""")
code("""import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path.cwd()
if not (ROOT / "results").exists():
    ROOT = ROOT.parent
DEV, OOS = ROOT / "results" / "dev", ROOT / "results" / "oos"

# Renkler: sabit sırada kategorik palet (renk körlüğü testi yapıldı); metin her zaman nötr gri
COL = {"b_kmeans": "#257de0", "c_hmm": "#f47230", "a_static": "#00b894",
       "bench_6040": "#f2a600", "bench_spy": "#ee7fac", "d_emergency": "#6a4ce2", "e_trend": "#008a17"}
NAME = {"b_kmeans": "K-Means rejim", "c_hmm": "HMM rejim", "a_static": "Eşit dağılım (1/3)",
        "bench_6040": "60/40 SPY/IEF", "bench_spy": "SPY al-tut", "d_emergency": "K-Means + emergency", "e_trend": "+ trend filtresi (e)"}
ASSET_COL = {"SPY": "#257de0", "IEF": "#f47230", "GLD": "#00b894", "CASH": "#f2a600"}
REGIME_COL = ["#84b9f3", "#257de0", "#0f4a96", "#0e3d7e"]   # tek renk tonu: açık = sakin, koyu = stres
TEXT, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "figure.figsize": (11, 4.5), "figure.dpi": 110, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#eeeeee",
    "grid.linewidth": 0.8, "lines.linewidth": 2, "font.size": 10, "legend.frameon": False,
})

def end_labels(ax, series: dict, fmt="{:.2f}"):
    \"\"\"Direct labels at the right end of each line (text in neutral ink, small colored marker).\"\"\"
    ys = sorted(((s.dropna().iloc[-1], k) for k, s in series.items()), reverse=True)
    lo, hi = ax.get_ylim()
    log = ax.get_yscale() == "log"
    gap = (np.log(hi) - np.log(lo)) * 0.05 if log else (hi - lo) * 0.05
    last = None
    for y, k in ys:
        if log:
            yy = y if last is None or np.log(last) - np.log(y) > gap else np.exp(np.log(last) - gap)
        else:
            yy = y if last is None or last - y > gap else last - gap
        x = series[k].dropna().index[-1]
        ax.annotate(f"{NAME.get(k, k)}  " + fmt.format(y), (x, yy), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
        last = yy
""")

md("""## 1. Özet tablo: 2005–2016, maliyetler dahil (7 bps)
Tüm versiyonlar ve benchmark'lar aynı maliyetle (alım satım başına %0.05 komisyon + %0.02 slippage), aynı tarihlerde ve sinyalden bir gün sonra işlem yapacak şekilde hesaplandı.""")
code("""summary = pd.read_csv(DEV / "summary.csv", index_col=0).rename(index=NAME)
fmt = {"CAGR": "{:.1%}", "Vol": "{:.1%}", "Sharpe": "{:.2f}", "Sortino": "{:.2f}",
       "MaxDD": "{:.1%}", "Calmar": "{:.2f}", "Months": "{:.0f}", "Turnover/yr": "{:.2f}"}
summary.style.format(fmt)""")

md("""## 2. Servet eğrisi: 1 dolar ne oldu?
Logaritmik eksen kullanıyoruz, böylece aynı yüzdelik değişim grafiğin her yerinde aynı yükseklikte görünüyor.""")
code("""mr = pd.read_csv(DEV / "monthly_returns.csv", index_col=0, parse_dates=True).loc[:"2016-12-31"]
wealth = {k: (1 + mr[k].dropna()).cumprod() for k in COL}
fig, ax = plt.subplots(figsize=(11, 5))
for k, s in wealth.items():
    ax.plot(s.index, s.values, color=COL[k], lw=2.4 if k == "b_kmeans" else 1.8, label=NAME[k])
ax.set_yscale("log"); ax.set_ylabel("1 $'ın değeri (log)")
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
ax.yaxis.set_major_locator(FixedLocator([0.75, 1, 1.25, 1.5, 2, 2.5]))
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f} $"))
ax.set_title("Servet eğrisi, 2005–2016 (dev)", loc="left", color=TEXT)
ax.legend(loc="upper left", ncol=3)
ax.set_xlim(right=s.index[-1] + pd.Timedelta(days=900))
end_labels(ax, wealth, "{:.2f} $")
plt.show()""")

md("""## 3. Drawdown: zirveden ne kadar aşağıdayız?
Rejim stratejisinin asıl iddiası bu grafikte: kriz dönemlerinde (2008) daha az kayıp.""")
code("""def dd(r):
    w = (1 + r.dropna()).cumprod(); peak = np.maximum.accumulate(np.r_[1.0, w.values])[1:]
    return pd.Series(w.values / peak - 1, index=w.index)
fig, ax = plt.subplots()
for k in ["bench_6040", "a_static", "b_kmeans", "d_emergency", "e_trend"]:
    d = dd(mr[k]); ax.plot(d.index, d.values * 100, color=COL[k], label=NAME[k])
ax.axhline(0, color="#999999", lw=1)
ax.set_ylabel("Zirveden düşüş (%)"); ax.set_title("Drawdown, 2005–2016", loc="left", color=TEXT)
ax.legend(loc="lower right"); plt.show()""")

md("""## 4. Model hangi ayı hangi rejime koydu? (K-Means)
Üst panelde VIX (korku endeksi), alt panelde modelin o ay verdiği rejim kararı var. Her karar sadece o tarihe kadar bilinen veriyle verildi. Rejimler her ay VIX ortalamasına göre yeniden sıralanıyor: 0 = en sakin.""")
code("""panel = pd.read_csv(DEV / "feature_panel.csv", index_col=0, parse_dates=True)
sig = pd.read_csv(DEV / "signals_b_kmeans.csv", index_col=0, parse_dates=True).loc[:"2016-12-31"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
v = panel.loc["2004-12-31":"2016-12-31", "vix"]
a1.plot(v.index, v.values, color=MUTED, lw=1.6); a1.set_ylabel("VIX")
a1.set_title("VIX ve K-Means rejim kararları", loc="left", color=TEXT)
k = int(sig["regime"].max()) + 1
for r in range(k):
    m = sig["regime"] == r
    a2.bar(sig.index[m], 1, width=28, color=REGIME_COL[r], label=f"Rejim {r}" + (" (sakin)" if r == 0 else " (stres)" if r == k - 1 else ""))
a2.set_yticks([]); a2.grid(False); a2.legend(ncol=k, loc="upper left", bbox_to_anchor=(0, -0.25))
plt.tight_layout(); plt.show()
sig["regime"].value_counts().sort_index().rename("ay sayısı").to_frame()""")

md("""## 5. Portföy ağırlıkları zaman içinde (K-Means)
Rejim değiştikçe para SPY, IEF, GLD ve nakit arasında nasıl kaydırılıyor? Hiçbir varlık %60'ı geçemiyor. İlk yıllarda model az örnek gördüğü için eşit dağılıma yakın duruyor (shrinkage).""")
code("""w = sig[["SPY", "IEF", "GLD", "CASH"]].clip(lower=0) * 100
fig, ax = plt.subplots()
ax.stackplot(w.index, *[w[c] for c in w.columns], colors=[ASSET_COL[c] for c in w.columns],
             labels=["SPY (hisse)", "IEF (tahvil)", "GLD (altın)", "Nakit"], edgecolor="white", linewidth=0.5, step="post")
ax.set_ylim(0, 100); ax.set_ylabel("Ağırlık (%)")
ax.set_title("K-Means stratejisinin hedef ağırlıkları", loc="left", color=TEXT)
ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.08)); plt.show()""")

md("""## 6. Robustness: sonuç tek bir ayara mı bağlı?
Aynı model k=3 ve k=4 ile, ayrıca 6 göstergeden biri tek tek çıkarılarak çalıştırıldı. Hepsi 2005–2016 dönemi. Kesik çizgi, eşit dağılımın Sharpe değeri. Çizginin sağında kalan varyantlar static karışımı geçiyor. Denenen **her** varyant burada ve `results/experiments_log.csv` dosyasında raporlanıyor.""")
code("""rob = pd.read_csv(DEV / "robustness.csv", index_col=0)
static_sharpe = pd.read_csv(DEV / "summary.csv", index_col=0).loc["a_static", "Sharpe"]
rob = rob.sort_values("Sharpe")
fig, ax = plt.subplots(figsize=(10, 6.5))
colors = [COL["b_kmeans"] if i.startswith("kmeans") else COL["c_hmm"] for i in rob.index]
ax.barh(rob.index, rob["Sharpe"], color=colors, height=0.7, edgecolor="white", linewidth=2)
ax.axvline(static_sharpe, color=MUTED, ls="--", lw=1.5)
ax.annotate(f"Eşit dağılım {static_sharpe:.2f}", (static_sharpe, len(rob) - 0.5), xytext=(4, 0),
            textcoords="offset points", fontsize=9, color=TEXT)
for y, val in enumerate(rob["Sharpe"]):
    ax.annotate(f"{val:.2f}", (val, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
ax.set_xlabel("Sharpe (2005–2016)"); ax.grid(axis="y", visible=False)
ax.set_title("Robustness: mavi = K-Means, turuncu = HMM", loc="left", color=TEXT)
plt.tight_layout(); plt.show()
rob[["CAGR", "Sharpe", "MaxDD", "Turnover/yr"]].sort_values("Sharpe", ascending=False).style.format(
    {"CAGR": "{:.1%}", "Sharpe": "{:.2f}", "MaxDD": "{:.1%}", "Turnover/yr": "{:.2f}"})""")

md("""## 7. Pre-registered değişiklikler (docs/pre_registration.md)
OOS'tan önce, kod yazılmadan **önce** iki değişiklik ve karar kuralları yazıya döküldü. Sonra sadece 2005–2016 verisinde denendi.

**HMM persistence filtresi (%70 güven eşiği): reddedildi.** Turnover düşmedi (1.80 → 1.81). Teşhisimiz yanlış çıktı: HMM'nin yüksek turnover'ı rejimlerin sık değişmesinden değil, her ay yeniden eğitilen modelin ağırlıkları kaydırmasından kaynaklanıyor. Önceden yazılan kural gereği HMM filtresiz kaldı.

**Yeni emergency kuralı (alarmda SPY yarıya): kabul edildi.** Eski kural hiçbir şeyi değiştirmiyordu. Yeni kural 2005–2016'da Calmar'ı 0.54'ten 0.62'ye çıkardı. Eşikler aynı ızgara ve aynı ölçütle seçildi. VIX 35 ile 40 neredeyse aynı sonucu veriyor, yani sonuç tek bir noktaya bağlı değil. VIX 25 ise çok sık alarm verip zarar ediyor.""")
code("""dec = json.loads((DEV / "prereg_decisions.json").read_text())
print(json.dumps(dec, indent=2, ensure_ascii=False))""")
code("""eg = pd.read_csv(DEV / "emergency_grid_halve_spy.csv")
piv = eg.pivot(index="vix", columns="credit_jump", values="Calmar")
fig, ax = plt.subplots(figsize=(7, 3.5))
styles = {0.3: ("#257de0", "-", 2, 8), 0.5: ("#f47230", "-", 5, 12), np.inf: ("#00b894", "--", 2, 7)}
for c in piv.columns:
    col, ls, lw, ms = styles[c]
    lab = "kredi kontrolü yok" if np.isinf(c) else f"kredi sıçraması > {c}"
    ax.plot(piv.index, piv[c], marker="o", ms=ms, color=col, ls=ls, lw=lw, label=lab)
ax.annotate("0.5 ile 'yok' üst üste", (40, piv.loc[40.0, 0.5]), xytext=(0, -16), textcoords="offset points", fontsize=8, color=MUTED, ha="center")
old = pd.read_csv(DEV / "emergency_grid.csv")["Calmar"].mean()
ax.axhline(old, color=MUTED, ls="--", lw=1.5)
ax.annotate(f"eski kural ≈ {old:.2f}", (piv.index[0], old), xytext=(0, -14), textcoords="offset points", fontsize=9, color=TEXT)
ax.set_xlabel("VIX eşiği"); ax.set_ylabel("Calmar (2005–2016)")
ax.set_title("Yeni emergency kuralı: eşik ızgarası", loc="left", color=TEXT); ax.legend(loc="lower right")
plt.show()
eg[["vix", "credit_jump", "Sharpe", "MaxDD", "Calmar", "Turnover/yr", "emergencies"]].style.format(
    {"Sharpe": "{:.3f}", "MaxDD": "{:.1%}", "Calmar": "{:.3f}", "Turnover/yr": "{:.2f}"})""")

md("""## 8. Versiyon e: trend filtresi (Faber, 2007)
Kural: Ay sonunda SPY son 10 ayın ortalama fiyatının altındaysa, SPY payı bir ay boyunca nakde geçer. Hiçbir parametre ayarlanmadı, 10 ay literatürden olduğu gibi alındı. Amaç belirli bir kriz değil, makro verinin geç fark ettiği her türlü hızlı çöküşü yakalamak. Alttaki grafikte filtrenin "kapalı" olduğu aylar gri bantla gösteriliyor.""")
code("""se = pd.read_csv(DEV / "signals_e_trend.csv", index_col=0, parse_dates=True).loc[:"2016-12-31"]
fig, ax = plt.subplots()
for k in ["b_kmeans", "d_emergency", "e_trend"]:
    d_ = dd(mr[k]); ax.plot(d_.index, d_.values * 100, color=COL[k], label=NAME[k])
for t in se.index[se["trend_off"].astype(bool)]:
    ax.axvspan(t, t + pd.offsets.MonthEnd(1), color="#dddddd", lw=0, zorder=0)
ax.axhline(0, color="#999999", lw=1); ax.set_ylabel("Zirveden düşüş (%)")
ax.set_title("Drawdown: trend filtresi SPY'yi nakde aldığında (gri)", loc="left", color=TEXT)
ax.legend(loc="lower right"); plt.show()
print("Filtrenin kapalı olduğu ay sayısı:", int(se["trend_off"].sum()))""")

md("""## 9. Sonuçlar şans eseri mi? (2005–2016)
**Bootstrap testi:** 144 ayı 6'şar aylık bloklar halinde rastgele yeniden örnekleyip Sharpe farkını 5.000 kez hesapladık. `p_one_sided` değeri, farkın sıfır ya da negatif çıktığı örneklerin oranı. Bu oran ne kadar küçükse fark o kadar "gerçek" demektir; 0.05 altı genelde anlamlı kabul edilir.

**Deflated Sharpe (DSR):** 58 farklı ayar denedik. Bu kadar denemede en iyisinin şans eseri ne kadar iyi görünebileceğini (`sr0_ann`) hesaplayıp Sharpe'ı buna göre "cezalandırıyor". DSR, gerçek Sharpe'ın sıfırdan büyük olma olasılığı.""")
code("""EV = DEV / "evaluation"
sig_t = pd.read_csv(EV / "significance.csv")
display(sig_t.assign(strategy=sig_t.strategy.map(lambda k: NAME.get(k, k)), vs=sig_t.vs.map(lambda k: NAME.get(k, k)))
        .style.format({"diff": "{:+.2f}", "ci_low": "{:+.2f}", "ci_high": "{:+.2f}", "p_one_sided": "{:.2f}"}).hide(axis="index"))
pd.read_csv(EV / "deflated_sharpe.csv", index_col=0).rename(index=NAME)[["sharpe_ann", "sr0_ann", "DSR"]].style.format("{:.2f}")""")
md("""**Nasıl okunmalı?** 12 yıllık veriyle hiçbir versiyonun Sharpe farkı istatistiksel olarak anlamlı değil, p değerleri 0.10–0.40 arasında. Yani "daha yüksek Sharpe" iddiası zayıf. Stratejinin asıl güçlü yanı **drawdown'ı azaltması**. Raporda bu ayrımı dürüstçe yapmak gerekiyor.""")

md("""### Asıl iddianın testi: krizde daha az kayıp (CVaR %5)
**CVaR %5**, en kötü %5'lik aylardaki ortalama getiri, yani "kötü günlerde ortalama ne kaybettik?" sorusunun cevabı. `diff` pozitifse strateji kötü aylarda daha az kaybediyor demektir. Test ve tüm ayarları OOS'tan önce pre-registration'a (addendum 3) yazıldı.""")
code("""cv = pd.read_csv(EV / "cvar_test.csv")
cv.assign(strategy=cv.strategy.map(lambda k: NAME.get(k, k)), vs=cv.vs.map(lambda k: NAME.get(k, k))).style.format(
    {"cvar_strategy": "{:.1%}", "cvar_vs": "{:.1%}", "diff": "{:+.1%}", "ci_low": "{:+.1%}", "ci_high": "{:+.1%}", "p_one_sided": "{:.3f}"}).hide(axis="index")""")

md("""## 10. Yıl yıl getiriler""")
code("""yr = pd.read_csv(EV / "yearly_returns.csv", index_col=0).rename(columns=NAME)
yr.style.format("{:.1%}").background_gradient(cmap="RdBu", vmin=-0.3, vmax=0.3, axis=None)""")

md("""## 11. Rejimler ekonomik olarak ne anlama geliyor?
Modelin canlı olarak her rejime koyduğu aylarda göstergelerin ortalaması:""")
code("""pd.read_csv(EV / "regime_profile.csv", index_col=0).style.format("{:.2f}").format({"months": "{:.0f}"})""")
md("""- **Rejim 0 (sakin, 107 ay):** düşük VIX, normal eğri, büyüyen sanayi.
- **Rejim 1 (ısınma, 15 ay):** daha yüksek enflasyon ve VIX, ama büyüme devam ediyor.
- **Rejim 2 (stres, 22 ay):** VIX 33, kredi spread'i %4, işsizlik artıyor, sanayi üretimi yıllık −%6. Yani resesyon.

K-Means'e kimse "resesyon" diye bir etiket vermedi. Model bu grupları kendi buldu; bu, **unsupervised learning**'in gücünü gösteren bir örnek.""")

md("""## 12. Profesyonellerle kıyas: benzer stratejili gerçek fonlar
Fon getirileri yönetim ücretleri düşüldükten sonraki rakamlar. **Style analysis** her fonun aylık getirisini SPY, IEF, GLD ve nakit ile açıklayan bir regresyon (ağırlıklar ≥ 0, toplamı 1, 36 aylık kayan pencere). Sonuç, fonun o dönemde örtük olarak ne tuttuğunun bir tahmini. R², bu dört varlığın fonu ne kadar iyi açıkladığını gösteriyor. Fonlar global çalıştığı için R² 1'in altında kalıyor.""")
code("""if (EV / "peers_summary.csv").exists():
    ps = pd.read_csv(EV / "peers_summary.csv", index_col=0)
    display(ps.rename(index=NAME)[["name", "first_month", "CAGR", "Vol", "Sharpe", "MaxDD", "Calmar"]].style.format(
        {"CAGR": "{:.1%}", "Vol": "{:.1%}", "Sharpe": "{:.2f}", "MaxDD": "{:.1%}", "Calmar": "{:.2f}"}))
    stl = pd.read_csv(EV / "peers_style.csv", index_col=0, parse_dates=True)
    funds = list(stl["fund"].unique())
    fig, axes = plt.subplots(1, len(funds) + 1, figsize=(15, 3.6), sharey=True, sharex=True)
    own = sig[["SPY", "IEF", "GLD", "CASH"]].clip(lower=0) * 100
    panels = [("Bizim K-Means (gerçek ağırlık)", own)] + [(f, stl[stl.fund == f][["SPY", "IEF", "GLD", "CASH"]] * 100) for f in funds]
    for ax, (title, w) in zip(axes, panels):
        ax.stackplot(w.index, *[w[c] for c in w.columns], colors=[ASSET_COL[c] for c in w.columns],
                     edgecolor="white", linewidth=0.3, labels=["SPY", "IEF", "GLD", "Nakit"])
        ax.set_title(title, loc="left", fontsize=9, color=TEXT); ax.set_ylim(0, 100)
        ax.xaxis.set_major_locator(mdates.YearLocator(4)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].set_ylabel("Ağırlık (%)"); axes[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8)
    plt.tight_layout(); plt.show()
    display(stl.groupby("fund")["R2"].mean().rename("ortalama R²").to_frame().style.format("{:.2f}"))
else:
    print("Fon verisi henüz indirilmedi (Actions → download-data → peers).")""")

md("""## 13. Out-of-sample (2017–2025): tek seferlik test
Bu bölüm `python scripts/run_oos.py --confirm` **bir kez** çalıştırılarak elde edilen sonuçları gösterir. Tüm kurallar `pre-oos-freeze` dalında (commit `8898a76`) donduruldu. Kilit dosyası (LOCK) OOS'un hangi commit'ten ve ne zaman çalıştığını gösteriyor.""")
code("""HAS_OOS = (OOS / "summary_oos.csv").exists()
if HAS_OOS:
    print((OOS / "LOCK").read_text())
    so = pd.read_csv(OOS / "summary_oos.csv", index_col=0)
    display(so.rename(index=NAME).style.format(fmt))
else:
    print("OOS testi henüz çalıştırılmadı.")""")
md("""### Başarı ölçütü (proposal'da önceden yazıldı)
1. Ana strateji (b), maliyetler sonrası **60/40'tan yüksek Sharpe ve daha küçük max drawdown** elde ediyor mu?
2. Rejim versiyonları (b, c, d) Sharpe'ta eşit dağılımı (a) geçiyor mu?""")
code("""if HAS_OOS:
    so = pd.read_csv(OOS / "summary_oos.csv", index_col=0)
    c1 = so.loc["b_kmeans", "Sharpe"] > so.loc["bench_6040", "Sharpe"] and so.loc["b_kmeans", "MaxDD"] > so.loc["bench_6040", "MaxDD"]
    print("1) b: Sharpe {:.2f} vs 60/40 {:.2f}; MaxDD {:.1%} vs {:.1%} ->".format(
        so.loc["b_kmeans", "Sharpe"], so.loc["bench_6040", "Sharpe"], so.loc["b_kmeans", "MaxDD"], so.loc["bench_6040", "MaxDD"]),
        "KARŞILANDI" if c1 else "KARŞILANMADI")
    for v in ["b_kmeans", "c_hmm", "d_emergency"]:
        ok = so.loc[v, "Sharpe"] > so.loc["a_static", "Sharpe"]
        print(f"2) {NAME[v]}: Sharpe {so.loc[v, 'Sharpe']:.2f} vs eşit dağılım {so.loc['a_static', 'Sharpe']:.2f} ->", "KARŞILANDI" if ok else "KARŞILANMADI")""")
code("""if HAS_OOS:
    mo = pd.read_csv(OOS / "monthly_returns.csv", index_col=0, parse_dates=True).loc["2017-01-01":]
    keys = [k for k in ["b_kmeans", "c_hmm", "d_emergency", "e_trend", "a_static", "bench_6040", "bench_spy"] if k in mo]
    w_oos = {k: (1 + mo[k].dropna()).cumprod() for k in keys}
    fig, ax = plt.subplots(figsize=(11, 5))
    for k in keys:
        ax.plot(w_oos[k].index, w_oos[k].values, color=COL[k], lw=2.4 if k == "b_kmeans" else 1.6, label=NAME[k])
    ax.set_ylabel("1 $'ın değeri"); ax.set_title("Servet eğrisi, 2017–2025 (OOS)", loc="left", color=TEXT)
    ax.legend(loc="upper left", ncol=3); ax.set_xlim(right=mo.index[-1] + pd.Timedelta(days=700))
    end_labels(ax, w_oos, "{:.2f} $"); plt.show()
    fig, ax = plt.subplots()
    for k in ["bench_6040", "a_static", "b_kmeans", "d_emergency", "e_trend"]:
        d_ = dd(mo[k]); ax.plot(d_.index, d_.values * 100, color=COL[k], label=NAME[k])
    ax.axhline(0, color="#999999", lw=1); ax.set_ylabel("Zirveden düşüş (%)")
    ax.set_title("Drawdown, 2017–2025 (OOS)", loc="left", color=TEXT); ax.legend(loc="lower left", ncol=2); plt.show()""")
md("""### Maliyet duyarlılığı, istatistik testleri, yıllık getiriler ve fonlar (OOS)""")
code("""if HAS_OOS:
    cs = pd.read_csv(OOS / "cost_sensitivity_oos.csv")
    display(cs.pivot(index="strategy", columns="cost_bps", values="Sharpe").rename(index=NAME).style.format("{:.2f}").set_caption("Sharpe, maliyet (bps) değiştikçe"))
    EO = OOS / "evaluation"
    for f, cap in [("significance.csv", "Sharpe farkı bootstrap testi"), ("cvar_test.csv", "CVaR %5 testi (kriz kaybı)")]:
        t = pd.read_csv(EO / f)
        display(t.assign(strategy=t.strategy.map(lambda k: NAME.get(k, k)), vs=t.vs.map(lambda k: NAME.get(k, k)))
                .style.format(precision=3).hide(axis="index").set_caption(cap))
    display(pd.read_csv(EO / "deflated_sharpe.csv", index_col=0).rename(index=NAME)[["sharpe_ann", "sr0_ann", "DSR"]].style.format("{:.2f}").set_caption("Deflated Sharpe"))
    display(pd.read_csv(EO / "yearly_returns.csv", index_col=0).loc[2017:].rename(columns=NAME).style.format("{:.1%}")
            .background_gradient(cmap="RdBu", vmin=-0.3, vmax=0.3, axis=None).set_caption("Yıllık getiriler"))
    display(pd.read_csv(EO / "regime_profile.csv", index_col=0).style.format("{:.2f}").set_caption("Rejim profili (OOS)"))
    if (EO / "peers_summary.csv").exists():
        ps = pd.read_csv(EO / "peers_summary.csv", index_col=0).rename(index=NAME)
        display(ps[["name", "CAGR", "Vol", "Sharpe", "MaxDD", "Calmar"]].style.format(
            {"CAGR": "{:.1%}", "Vol": "{:.1%}", "Sharpe": "{:.2f}", "MaxDD": "{:.1%}", "Calmar": "{:.2f}"}).set_caption("Gerçek fonlarla kıyas (OOS)"))""")
md("""### Rejime göre getiriler ve robustness (OOS)""")
code("""if HAS_OOS:
    display(pd.read_csv(OOS / "returns_by_regime_oos.csv").style.format(precision=4).hide(axis="index").set_caption("Rejim t ayında, getiri t+1 ayında (aylık ortalama)"))
    rb = pd.read_csv(OOS / "robustness_oos.csv")
    display(rb.pivot(index="variant", columns="period", values="Sharpe").sort_values("oos", ascending=False).style.format("{:.2f}").set_caption("Robustness: dev ve OOS Sharpe"))""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "analysis.ipynb"))
