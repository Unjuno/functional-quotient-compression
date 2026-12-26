"""A static offline comparison built purely from checked numeric records."""
from pathlib import Path
import json

here = Path(__file__).resolve().parents[1]
base = (here.parent / "matched" / "EXPLORER.html").read_text()
m = json.loads((here / "runs" / "DECISION.json").read_text())
a = json.loads((here / "runs" / "AUDIT.json").read_text())
r = json.loads((here.parent / "residual" / "runs" / "SUMMARY.json").read_text())
stats = dict(status=m["decision"],ortho=m["orthogonal_decision"], locations=a["sites"],
             files={k:v["bytes"] for k,v in a["files"].items()},
             panels={k:{"means":v["means"],"primary":v["primary"],"secondary":v["secondary"],
                        "interval":a["lists"][k]["intervals"]["rank8_dc"]["rank8"]}
                     for k,v in m["lists"].items()},
             private={key:{n:dict(accuracy=row["means"]["accuracy"],bytes=row["added_bytes"])
                           for n,row in values.items()} for key,values in r["methods"].items()
                       if key not in ("compiled","native")})
css="""
<style>
#moment{border:1px solid #528277;margin:18px 0 28px;background:#fcfefc}
#moment .line h2{margin-right:auto}
#moment p{max-width:970px}
#keyfind{background:#133f39;color:white;border-radius:12px;padding:18px 19px;margin:15px 0 18px}
#keyfind p{margin:0}
#keyfind .smallnote{font-size:13px;color:#c8ded6}
#keyfind .big{font-size:clamp(22px,3.4vw,38px);font-weight:700;font-variant-numeric:tabular-nums;line-height:1.35}
#moment .seg{padding:6px 9px;font-size:13px;border-radius:5px;background:#f0eee9;margin:2px;display:inline-block}
#moment .good{background:#dfefe6;color:#135141}
#moment .miss{background:#fbe6d5;color:#893c12}
#moment .chosen{background:#e1f2e8}
#moment .fine{font-variant-numeric:tabular-nums;background:#f1f5ef;border-radius:5px;padding:12px 14px;margin-top:10px}
#moment .scale{position:relative;display:block;height:8px;overflow:hidden;background:#e2e9e5;border-radius:4px;width:100%;min-width:100px;margin-top:3px}
#moment .fill{display:block;background:#528c81;height:100%}
#moment .chosen .fill{background:#0c5d4c}
.navigation{display:flex;gap:14px;flex-wrap:wrap;margin:8px 0}.navigation a{font-size:14px;font-weight:600}
</style>
"""
panel="""
<section class="box" id="moment">
<div class="line"><h2>追加検証　空間平均を残す効果</h2><span id="dcstate" class="state"></span></div>
<p>各フィルタの16×16個の値を平均すると、そのフィルタが一様な明るさにどう反応するかが分かります。低ランク化の際にこの平均だけを正確に保ち、残りを圧縮しました。波長ごとの例外表は使いません。</p>
<div class="line"><div class="tabs"><button id="mC">構成 C</button><button id="mD">構成 D</button></div><small id="mcases"></small></div>
<div id="keyfind"><p class="smallnote">ランク8の正解率　通常 → 平均を保持</p><div class="big" id="achange"></div><p id="aextra"></p></div>
<div class="tablewrap"><table><thead><tr><th>方式</th><th>正解率</th><th>公式との<br>予測一致率</th><th>特徴誤差</th><th>生成部 MB</th><th>全体 MB</th><th>生成 ms</th><th>16枚 ms</th></tr></thead><tbody id="mtable"></tbody></table></div>
<p class="minor">上の対照は平均値と同じ保存量で市松模様の成分を残します。特徴誤差は公式モデルの画像特徴との相対誤差です。構成CとDは同じ455枚の異なるバンドを使います。</p>
<div class="fine"><div class="line"><b>通常のランク8に平均を加えた効果</b><small id="mg1"></small></div><div id="mtests"></div><div id="ciMoment"></div></div>
<div class="fine"><div class="line"><b>さらに直交変換を加えた効果</b><small id="mg2"></small></div><div id="mothertests"></div></div>
<p class="minor" style="margin-top:12px">判定には両構成の条件をすべて満たす必要があります。正解率は固定した3組の分類器の平均です。新規画像のうち牧草地は0枚です。新しい画像を使いましたが、過去の評価と地理的重複があります。</p>
</section>
"""
repair="""
<section class="box" id="repair"><h2>705 nmの既知のフィルタだけを補うとどうなるか</h2>
<p>地域Cの461枚を使った原因分析です。公式フィルタと圧縮版の差を一部だけ保存しました。上の共通の平均成分の追試に先立つ観測です。</p>
<div class="tablewrap"><table><thead><tr><th>方式</th><th>補正なし</th><th>ランク1補正</th><th>追加費用</th><th>705 nm全体</th><th>他8バンド全体</th></tr></thead><tbody id="repairrows"></tbody></table></div>
<p class="minor">705 nmのフィルタ全体の保存には約0.79 MB、他の8バンドには約6.29 MBの追加容量が必要です。既知の構成を使った診断なので、新規データでの成績とは分けて扱います。</p></section>
"""
script="""
const methodsE={native:"公式 DOFA",rank8:"ランク8",rank8_dc:"ランク8＋平均",rank8_ac:"ランク8＋市松模様",rank9:"ランク9",rank11:"ランク11",mirror:"直交変換",mirror_dc:"直交変換＋平均",free:"制約なし",free_dc:"制約なし＋平均",compiled:"2構成を保存"};
const testLabels={quality:"精度・一致率",feature:"特徴誤差",agreement:"一致率の上昇",bytes:"保存量",gen:"生成速度",batch:"推論速度",vs_rank11:"ランク11との差",accuracy:"他方式への優位",time:"生成時間"};
function gatesHTML(gates){return Object.entries(gates).map(([key,v])=>'<span class="seg '+(v?"good":"miss")+'">'+testLabels[key]+(v?" ○":" ×")+'</span>').join("")}
function showE(k){
 const p=momentData.panels[k],z=p.means,t=z.rank8_dc,base=z.rank8;
 el("mC").setAttribute("aria-pressed",k==="C");el("mD").setAttribute("aria-pressed",k==="D");
 el("dcstate").textContent="平均の保持　"+momentData.status;
 el("mcases").textContent=momentData.locations.n+"枚 ／ "+momentData.locations.spatial_cells+"区画 ／ 両構成で共通";
 el("achange").textContent=pct(base.accuracy)+" → "+pct(t.accuracy);
 el("aextra").textContent="追加 "+(t.bytes-base.bytes).toLocaleString("ja")+" B ／ 公式との差 "+pp(t.accuracy-z.native.accuracy)+"ポイント";
 el("mtable").innerHTML=Object.entries(methodsE).map(([key,label])=>{
  const row=z[key];return '<tr class="'+(key==="rank8_dc"?"chosen":"")+'"><td>'+label+'</td><td>'+pct(row.accuracy)+'<span class="scale"><span class="fill" style="width:'+100*row.accuracy+'%"></span></span></td><td>'+pct(row.agreement)+'</td><td>'+pct(row.feature)+'</td><td>'+mb(momentData.files[key])+'</td><td>'+mb(row.bytes)+'</td><td>'+row.generator_ms.toFixed(2)+'</td><td>'+row.batch_ms.toFixed(1)+'</td></tr>'
 }).join("");
 el("mg1").textContent="両構成の判定　"+momentData.status;
 el("mg2").textContent="両構成の判定　"+momentData.ortho;
 el("mtests").innerHTML=gatesHTML(p.primary);
 el("mothertests").innerHTML=gatesHTML(p.secondary);
 el("ciMoment").textContent="通常のランク8に対する正解率差の95%区間　"+pp(p.interval[0])+" 〜 "+pp(p.interval[1])+"ポイント";
}
el("mC").onclick=()=>showE("C");el("mD").onclick=()=>showE("D");showE("C");
el("repairrows").innerHTML=Object.entries(momentData.private).map(([key,v])=>'<tr><td>'+labels[key]+'</td><td>'+pct(v.original.accuracy)+'</td><td>'+pct(v.rank1.accuracy)+'</td><td>'+v.rank1.bytes.toLocaleString("ja")+' B</td><td>'+pct(v.one.accuracy)+'</td><td>'+pct(v.others.accuracy)+'</td></tr>').join("");
"""
base=base.replace("</head>",css+"</head>")
base=base.replace('<a href="#matched">追試と追加診断へ ↓</a></header>',
    '<nav class="navigation"><a href="#moment">平均成分の追試</a><a href="#original">初回の評価</a><a href="#matched">分類器の追試</a><a href="#repair">波長別の補正</a></nav></header>'+panel+'<h2 id="original">初回　学習時と異なるバンド構成での評価</h2>')
base=base.replace('<footer ',repair+'<footer ').replace('</script>',"const momentData="+json.dumps(stats,separators=(",",":"))+";"+script+"</script>")
base=base.replace("MA-1079　/　DOFA ViT-B　初回","MA-1079　/　DOFA ViT-B").replace('id="status" class="state"','id="status" class="state" aria-label="初回の判定"')
base=base.replace('el("status").textContent=data.status','el("status").textContent="初回 "+data.status')
base=base.replace("上の対照は平均値と同じ保存量で", "市松模様の対照は平均値と同じ保存量で")
(here/"EXPLORER.html").write_text(base)
