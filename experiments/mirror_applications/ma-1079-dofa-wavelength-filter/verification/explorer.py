"""Produce the offline comparison from the frozen audit and derived gates."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
def get(name):
    return json.loads((root / "runs" / name).read_text())
audit = get("AUDIT.json")
dec = get("DECISION.json")
payload = {"status":dec["decision"],"gates":dec["gates"],"means":dec["means"],
           "panels":{k: {"n":p["sites"]["n"],"cells":p["sites"]["spatial_cells"],
                         "nm":p["nm"],"timing": {m: [t["generator"]["median_ms"],t["batch16"]["images_per_second"]]
                                                  for m,t in p["timing"].items()},
                         "band": {m:v["kernel"]["band_relative"] for m,v in p["methods"].items()},
                         "ci":p["bootstrap_mirror_minus"]}
                     for k,p in audit["panels"].items()}}
header = """<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MA-1079 ｜ 衛星画像の波長フィルタ</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5ef;color:#192d2d;font:15px/1.6 system-ui,sans-serif}main{max-width:1190px;margin:auto;padding:36px 26px 60px}h1,h2,p{margin:0 0 12px}h1{font-size:clamp(23px,4.2vw,44px);letter-spacing:-.04em;line-height:1.28}h2{font-size:19px}header{padding:20px 0 16px;border-top:4px solid #183a38}small,.minor{color:#506361;font-size:13px}.meta{display:flex;justify-content:space-between;align-items:center;color:#426562;font-size:12px;letter-spacing:.09em;font-weight:700;margin-bottom:16px}.state{color:#82340e;background:#fae5d0;padding:3px 11px;border-radius:4px}.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:15px}button,select{background:white;color:#204944;font:inherit;cursor:pointer;border:1px solid #bac9c1;border-radius:7px;padding:7px 13px}button[aria-pressed=true]{background:#173e3a;color:#fff;border-color:#173e3a}button:focus-visible,select:focus-visible{outline:3px solid #c97a1a;outline-offset:2px}.box{background:white;border:1px solid #d6dfd7;border-radius:13px;padding:19px;margin-top:16px}.grid{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:16px}.line{display:flex;align-items:baseline;gap:12px;justify-content:space-between;flex-wrap:wrap}.tablewrap{overflow-x:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums;font-size:14px;text-align:right}th,td{border-bottom:1px solid #e8ece9;padding:9px 8px}th{font-size:12px;color:#45615e}th:first-child,td:first-child{text-align:left}tr:last-child td{border:0}tr.chosen{background:#e2f3ea}td button{font-size:14px;border:0;background:transparent;padding:0;text-align:left;text-decoration:underline;text-underline-offset:3px;text-decoration-color:#9baea8}.chip{display:flex;gap:5px;flex-wrap:wrap}.chip span{display:inline-block;background:#eaf0ec;color:#24514b;padding:5px 9px;border-radius:6px;font-size:13px;font-variant-numeric:tabular-nums}.chip .held{background:#fbe7cf;color:#803006}.bars{display:grid;gap:8px;margin:14px 0 18px}.bar{display:grid;grid-template-columns:64px 1fr 60px;align-items:center;gap:8px;font-size:13px}.bar i{display:block;height:9px;background:#e8efec;border-radius:2px}.bar b{display:block;background:#257466;height:100%;border-radius:2px}.bar .orange{background:#bc5319}.bar em{font-style:normal;text-align:right;font-variant-numeric:tabular-nums}.primary{color:#155648;font-weight:700}.accent{color:#9d4010;font-weight:700}.pair{display:flex;justify-content:space-between;gap:10px;padding:7px 0;border-bottom:1px solid #eff1ee}.pair b{font-variant-numeric:tabular-nums}#callout{padding:14px 16px;background:#e0ede5;border-left:4px solid #236853;border-radius:3px;margin:10px 0}footer{margin-top:20px}label{display:grid;gap:4px;font-size:13px;margin-bottom:10px}select{max-width:100%;width:100%}#bandlist{margin:4px 0 10px}.method{font-weight:700}.sub{color:#56716d}a{color:#16634e}p{overflow-wrap:anywhere}@media(max-width:800px){.grid{grid-template-columns:minmax(0,1fr);gap:0}main{padding:20px 12px 36px}.box{padding:14px}.meta{font-size:11px}th,td{padding:7px 6px}.tablewrap{padding-bottom:6px}}
</style></head><body><main>
<header><div class="meta"><span>MA-1079　/　DOFA ViT-B</span><span id="status" class="state"></span></div>
<h1>波長フィルタをどこまで共有できるか</h1><p>EuroSATの土地被覆10分類。全方式で同じ12層のモデルと分類器を使い、画像の入力フィルタだけを変更しました。</p></header>
<div class="tabs"><button id="a">地域 A</button><button id="b">地域 B</button></div>
<div class="line"><div class="chip" id="bandlist"></div><div class="minor" id="support"></div></div>
<div class="minor">橙はフィルタ圧縮の学習から除外した中心波長です。2地域は異なる場所と波長の組み合わせです。</div>
<p id="callout"></p>
<div class="grid"><section class="box"><div class="line"><h2>比較する方式</h2><small>方式名で詳細を表示</small></div>
<div class="tablewrap"><table><thead><tr><th>方式</th><th>正解率</th><th>全体 MB</th><th>生成部 MB</th><th>枚/秒</th></tr></thead><tbody id="body"></tbody></table></div>
<p class="minor">1 MB = 1,000,000 bytes。生成部には波長処理や辞書も含みます。枚/秒はCPUで16枚をまとめて処理したときの中央値から算出しました。</p>
</section><section class="box"><h2>波長ごとの相対誤差</h2><label>詳しく見る方式<select id="method"></select></label>
<div id="detail"></div><div id="bars" class="bars"></div>
<p class="minor" id="range"></p><p class="minor">各バンドで公式フィルタとの差のノルムを公式のノルムで割った値です。短い棒ほど元のフィルタに近くなります。</p></section></div>
<section class="box"><h2>読み方</h2><p>分類器の学習サンプルを変えた3回の平均です。共通本体の保存量は約340.3 MBです。固定2構成の方式は、両方のフィルタをあらかじめ保存します。新しい波長構成には対応しません。</p>
<p id="uncertainty"></p><p id="limits"></p>
<span class="minor">同一のSentinel-2系列と64×64画像を使用。位置埋め込みを補間しました。事前学習での地域や波長の重複は未確認です。</span></section>
<footer class="minor">DOFA © Zhitong Xiong et al. · EuroSAT © Helber et al. · Contains modified Copernicus Sentinel data · MA-1079 · 2026-12-26</footer>
</main><script>const data="""
body = """
const labels={native:"公式 DOFA",constant:"全波長で共有",linear_nm:"波長の線形補間",rank_r:"低ランク 8",rank_equal:"低ランク 11",ls_map:"制約なしの変換",mirror:"Mirror 直交変換",private:"低ランク＋例外3個",rank_2r:"低ランク 16",compiled:"固定2構成の保存"};
const el=id=>document.getElementById(id),pct=v=>(100*v).toFixed(2)+"%",mb=v=>(v/1e6).toFixed(2),pp=v=>(v>0?"+":"")+(100*v).toFixed(2);
let region="A",choice="mirror";
el("status").textContent=data.status;
el("method").innerHTML=Object.keys(labels).map(k=>'<option value="'+k+'">'+labels[k]+'</option>').join("");
function render(){
const panel=data.panels[region], rows=data.means[region], gates=data.gates[region], m=rows.mirror,n=rows.native,cur=rows[choice];
el("a").setAttribute("aria-pressed",region==="A");el("b").setAttribute("aria-pressed",region==="B");
el("method").value=choice;
el("bandlist").innerHTML=panel.nm.map(x=>'<span class="'+([443,705,865].includes(x)?"held":"")+'">'+x+" nm</span>").join("");
el("support").textContent=panel.n+"枚 ／ "+panel.cells+"区画";
el("body").innerHTML=Object.keys(labels).map(k=>{let v=rows[k];return '<tr class="'+(k===choice?"chosen":"")+'"><td><button data-name="'+k+'">'+labels[k]+'</button></td><td>'+pct(v.accuracy)+'</td><td>'+mb(v.total_bytes)+'</td><td>'+mb(v.generator_bytes)+'</td><td>'+panel.timing[k][1].toFixed(1)+'</td></tr>'}).join("");
el("body").querySelectorAll("button").forEach(b=>b.onclick=()=>{choice=b.dataset.name;render();});
el("callout").textContent="地域 "+region+" でMirrorの全体保存量は公式より"+pct(1-m.total_bytes/n.total_bytes)+"少なく、正解率の差は"+pp(m.accuracy-n.accuracy)+"ポイントでした。同程度以下の保存量で最も正解率が高い対照は「"+labels[gates.best]+"」です。";
const pairs=[["正解率の公式との差",pp(cur.accuracy-n.accuracy)+" pt"],["マクロF1",pct(cur.macro_f1)],["生成時間",panel.timing[choice][0].toFixed(3)+" ms"],["全フィルタ相対誤差",pct(cur.kernel_error)],["全体の保存量",cur.total_bytes.toLocaleString("ja")+" B"]];
el("detail").innerHTML=pairs.map(([k,v])=>'<div class="pair"><span>'+k+'</span><b>'+v+'</b></div>').join("");
const band=panel.band[choice], scale=Math.max(.1,Math.ceil(10*Math.max(...Object.values(band)))/10);
el("bars").innerHTML=panel.nm.map(x=>'<div class="bar"><span>'+x+' nm</span><i><b class="'+([443,705,865].includes(x)?"orange":"")+'" style="width:'+(100*band[x]/scale)+'%"></b></i><em>'+pct(band[x])+'</em></div>').join("");
el("range").textContent="この図の横軸は 0〜"+Math.round(scale*100)+"% です。";
el("uncertainty").textContent="Mirrorと「"+labels[gates.best]+"」の正解率差は"+pp(gates.gap)+"ポイント。0.5度区画単位の対応付きブートストラップ95%区間は "+pp(gates.ci95[0])+" 〜 "+pp(gates.ci95[1])+" ポイントです。対照は各地域の平均正解率で選択したため、この区間は記述的です。";
const invalid=["A","B"].filter(k=>!data.gates[k].gates.support);
el("limits").textContent=invalid.length?"地域 "+invalid.join("・")+" は事前に定めた公式モデルの精度か標本数の条件を満たさず、主仮説は判定保留です。":"両地域で事前に定めた公式モデルの精度と標本数の条件を満たしました。総合判定では保存量、速度、精度および単純な対照に対する改善を同時に求めました。";
}
el("a").onclick=()=>{region="A";render()};el("b").onclick=()=>{region="B";render()};el("method").onchange=e=>{choice=e.target.value;render()};render();
</script></body></html>"""
(root / "EXPLORER.html").write_text(header + json.dumps(payload, separators=(",",":")) + ";" + body)
