"""Add the new, separate matched-head results to the offline parent viewer."""
import json
from pathlib import Path

here = Path(__file__).resolve().parents[1]
source = (here.parent/"EXPLORER.html").read_text()
report = json.loads((here/"runs"/"AUDIT.json").read_text())
verdict = json.loads((here/"runs"/"DECISION.json").read_text())
base = json.loads((here.parent/"diagnostic"/"runs"/"SUMMARY.json").read_text())
data = {"decision":verdict["decision"],"panels":{},"diagnostic":{}}
for k,row in base["panels"].items():
    data["diagnostic"][k] = {m:sum(v["accuracy"] for v in values.values())/len(values)
                             for m,values in row["metrics"].items()}
for k,p in report["panels"].items():
    summary = verdict["panels"][k]
    data["panels"][k] = {"facts": p["sites"], "best":summary["best"],"gap":summary["gap"],
                         "ci":summary["ci95"],"means":summary["means"],
                         "ms":{m: v["generator"]["median_ms"] for m,v in p["timing"].items()}}
html = """
<section class="box" id="matched"><div class="line"><h2>追試　分類器を波長構成に合わせるとどうなるか</h2><b class="state" id="second"></b></div>
<p>初回とは異なる画像と9バンドの2構成を使用しました。フィルタ生成部は初回のままです。分類器と振り分け情報の容量も加算しています。</p>
<div class="tabs"><button id="regionC">地域 C</button><button id="regionD">地域 D</button></div>
<div class="line"><small id="n2"></small><small>正解率は各方式3回の平均</small></div>
<div id="secondNote" class="minor" style="margin:12px 0"></div>
<div class="tablewrap"><table><thead><tr><th>フィルタ生成</th><th>元の分類器</th><th>1個を共用</th><th>構成別に2個</th><th>全体 MB</th><th>生成 ms</th></tr></thead><tbody id="secondBody"></tbody></table></div>
<p class="minor">保存量は分類器を2個持つ構成です。共用時は30,969バイト減ります。「元の分類器」は8バンドで学習した別の3シードです。波長を知ったうえでの分類器の学習を許可しており、未知センサーへの無調整転移とは分けて評価しています。</p>
</section>
<section class="box"><h2>同じ地点でバンドを入れ替えた追加診断</h2>
<p>公式DOFAと最初の分類器を固定しました。Aの構成を起点に、705 nmに相当する画像またはフィルタを740 nmに替えたときの正解率です。</p>
<div class="tablewrap"><table><thead><tr><th>地点</th><th>学習時8バンド</th><th>Aの6バンド</th><th>画像だけ</th><th>フィルタだけ</th><th>両方</th></tr></thead><tbody id="diag"></tbody></table></div>
<p class="minor">この診断は初回と同じ画像に基づきます。片方だけの置換は、実測波長とフィルタを意図的にずらした条件です。</p></section>
"""
js = """
el("second").textContent=extra.decision;
let matchedRegion="C";
function changeSecond(k){
 matchedRegion=k;
 const p=extra.panels[k], z=p.means;
 el("regionC").setAttribute("aria-pressed",k==="C");el("regionD").setAttribute("aria-pressed",k==="D");
 const cats=Object.values(p.facts.per_class).filter(n=>n>0).length;
 el("n2").textContent=p.facts.n+"枚 ／ "+p.facts.spatial_cells+"区画 ／ "+cats+"クラス";
 el("secondNote").textContent="Mirrorと対照「"+labels[p.best]+"」の差は "+pp(p.gap)+" ポイント。対応する95%区間は "+pp(p.ci[0])+" 〜 "+pp(p.ci[1])+" ポイントです。";
 el("secondBody").innerHTML=Object.keys(labels).map(m=>{
  const row=z[m];return '<tr class="'+(m==="mirror"?"chosen":"")+'"><td>'+labels[m]+'</td><td>'+pct(row.source.accuracy)+'</td><td>'+pct(row.pooled.accuracy)+'</td><td>'+pct(row.matched.accuracy)+'</td><td>'+mb(row.bytes.matched)+'</td><td>'+p.ms[m].toFixed(2)+'</td></tr>';
 }).join("");
}
el("regionC").onclick=()=>changeSecond("C");el("regionD").onclick=()=>changeSecond("D");
changeSecond("C");
el("diag").innerHTML=["val","A","B"].map(k=>'<tr><td>'+(k==="val"?"開発":"地域 "+k)+'</td>'+["train","A","A_image","A_filter","A_both"].map(m=>'<td>'+pct(extra.diagnostic[k][m])+'</td>').join("")+'</tr>').join("");
"""
source = source.replace("<footer ", html+"<footer ").replace("</script>", "const extra="+json.dumps(data,separators=(",",":"))+";"+js+"</script>")
source = source.replace("MA-1079　/　DOFA ViT-B", "MA-1079　/　DOFA ViT-B　初回")
source = source.replace("</header>",'<a href="#matched">追試と追加診断へ ↓</a></header>')
(here/"EXPLORER.html").write_text(source)
