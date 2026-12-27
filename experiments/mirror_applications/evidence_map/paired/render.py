"""Offline Japanese summary of the descriptive pairs."""

from html import escape
from paired import ROOT, rows


def make():
    docs = rows(ROOT / "SUMMARY.csv")
    html = """<!doctype html><html lang=ja><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>共有構造と独立機能の比較</title>
<style>body{font:16px/1.7 system-ui;color:#152f38;margin:auto;max-width:1040px;background:#f3f6f4;padding:20px}h1{font-size:clamp(23px,4vw,36px);margin:0}small,b{color:#18675d}summary{cursor:pointer}details{background:white;padding:14px 18px;margin:9px 0;border-radius:8px;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:6px;text-align:right;border-bottom:1px solid #def}td:first-child,th:first-child{text-align:left}input,select{font:inherit;padding:6px;max-width:90%;margin:4px}a{color:#18675d}.scroll{overflow:auto}strong{color:#9f4919}</style>
<small>MIRROR / VIEW　・　合成課題の再集計</small><h1>共有構造が崩れると何が変わるか</h1>
<p>世界ごとに比較できた45件中 <b>43件</b> で、独立条件に移ると基準法に対する提案法の品質差が悪化しました。例外のMA-048とMA-248も両条件で基準法を下回りました。全世界で保存量と品質のパレート前線に残ったのは、構造が合う条件で39件、独立条件で25件です。</p>
<p>事後に選んだ合成課題141組と、集計値のみのMA-325を別枠で掲載。各行を開くと比較できます。差の変化は正なら提案法に不利です。指標の単位が異なるため、値の大きさは試験間で比較できません。</p>
<input type=search aria-label="検索" placeholder="ID・方式・対象で検索"><select aria-label="判定"><option value="">全判定</option><option>FAIL</option><option>PROMISING</option></select> <output></output>"""
    for d in docs:
        e = {k: escape(v) for k, v in d.items()}
        delta = float(d["delta"])
        html += f"""<details data-state="{e["status"]}"><summary><b>{e["id"]}</b>　{e["area"]} ／ {e["object"]}　{e["status"]}　差の変化 {delta:+.4g}</summary>
<p>{e["metric"]}（{"大きい" if int(d["higher"]) else "小さい"}ほど良い）　{e["pairs"] + "組" if int(d["pairs"]) else "集計のみ"}　基準は{e["reference_note"]}</p>
<div class=scroll><table><tr><th>方式</th><th>構造一致</th><th>独立</th><th>保存 B（同順）</th></tr>"""
        for k, label in [
            ("proposed", "提案"),
            ("reference", "基準"),
            ("simple", "比較"),
        ]:
            vals = [float(d[c + "_" + k]) for c in ["aligned", "independent"]]
            sizes = [
                float(d[c + "_" + k + "_bytes"]) for c in ["aligned", "independent"]
            ]
            html += f"<tr><td>{label} · {e[k]}</td><td>{vals[0]:.5g}</td><td>{vals[1]:.5g}</td><td>{sizes[0]:,.0f} / {sizes[1]:,.0f}</td></tr>"
        rate = " / ".join(
            f"{float(d[c + '_rate_ratio']):.3f}倍"
            if d[c + "_rate_ratio"]
            else "記録なし"
            for c in ["aligned", "independent"]
        )
        html += f"""</table></div><p>推論速度の基準比　{rate}　｜　提案が前線に残った数　{e["aligned_frontier"]} / {e["independent_frontier"]}</p>
<a href="https://github.com/Unjuno/functional-quotient-compression/blob/{e["revision"]}/{e["folder"]}/{e["table"]}">固定コミットの元データ</a></details>"""
    html += """<p>品質は平均、実測保存量と推論速度比は中央値。前線は全比較法のうち、同等以上の品質と同等以下の保存量を両立し一方を改善する別手法がない点です。速度には復元を含まない試験があります。MA-248はモデルのみ。各判定は元の判定を維持しています。</p>
<script>const q=document.querySelector('input'),s=document.querySelector('select'),a=[...document.querySelectorAll('details')];function update(){let n=0;for(let d of a){d.hidden=!!((s.value&&s.value!==d.dataset.state)||!d.textContent.toLowerCase().includes(q.value.trim().toLowerCase()));if(!d.hidden)n++}document.querySelector('output').textContent=n+' 件'}q.oninput=s.onchange=update;update()</script></html>"""
    (ROOT / "PAIRED.html").write_text(html)


if __name__ == "__main__":
    make()
