import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy.stats import dunnett, levene, shapiro
from statsmodels.stats.power import FTestAnovaPower
import plotly.express as px
import plotly.graph_objects as go
import io

# ============================================================
# ページ設定
# ============================================================
st.set_page_config(page_title="多重比較学習アプリ", layout="wide")
st.title("🥔 Tukey検定 & Dunnett検定 学習アプリ")
st.caption("ジャガイモ品種試験データを例に、多重比較の考え方を学びます。")


# ============================================================
# ユーティリティ関数
# ============================================================

def compact_letter_display(sig_pairs: set, groups_by_mean: list) -> dict:
    """
    Piepho (2004) スタイルの Compact Letter Display (CLD) を計算する。

    Parameters
    ----------
    sig_pairs : set of frozenset({g1, g2})
        有意差が認められたグループペアの集合
    groups_by_mean : list
        平均値の高い順に並べたグループ名リスト

    Returns
    -------
    dict : {グループ名: アルファベット文字列}
    """
    alphabet = 'abcdefghijklmnopqrstuvwxyz'
    letter_sets: list[set] = []

    # ① 前向きパス: 平均値の高い順に各グループをレタースセットへ割り当て
    for g in groups_by_mean:
        placed = False
        for ls in letter_sets:
            # 既存セットの全メンバーと有意差なし → セットに追加
            if all(frozenset({g, m}) not in sig_pairs for m in ls):
                ls.add(g)
                placed = True
        if not placed:
            # どのセットにも属せない場合は新規セットを作成
            letter_sets.append({g})

    # ② 後向き拡張パス: A=a, B=ab, C=b のような中間グループを正確に処理
    #    （前向きパスだけでは B が 'a' のみになるケースがある）
    changed = True
    while changed:
        changed = False
        for ls in letter_sets:
            for g in groups_by_mean:
                if g not in ls and all(frozenset({g, m}) not in sig_pairs for m in ls):
                    ls.add(g)
                    changed = True

    # ③ レターの割り当て
    group_letters: dict[str, list] = {g: [] for g in groups_by_mean}
    for i, ls in enumerate(letter_sets):
        for g in ls:
            group_letters[g].append(alphabet[i % len(alphabet)])

    return {g: ''.join(sorted(v)) for g, v in group_letters.items()}


def run_assumption_tests(df: pd.DataFrame, group_col: str, value_col: str):
    """等分散性（Levene 検定）と正規性（Shapiro-Wilk 検定）を実行"""
    groups = df[group_col].unique()
    group_data = [df[df[group_col] == g][value_col].dropna().values for g in groups]

    stat_lev, p_lev = levene(*group_data)

    shapiro_rows = []
    for g, d in zip(groups, group_data):
        if len(d) >= 3:
            stat_sw, p_sw = shapiro(d)
            shapiro_rows.append({
                'グループ': g,
                'W統計量': round(stat_sw, 4),
                'p値': round(p_sw, 4),
                '正規性': '✅ OK' if p_sw >= 0.05 else '⚠️ 要確認'
            })

    return stat_lev, p_lev, pd.DataFrame(shapiro_rows)


def run_tukey(df: pd.DataFrame, group_col: str, value_col: str):
    """Tukey HSD 検定 + 正確な CLD を実行"""
    res = pairwise_tukeyhsd(df[value_col], df[group_col])

    # 有意差ペアを抽出
    data = res.summary().data[1:]
    sig_pairs = set()
    for row in data:
        g1, g2, reject = str(row[0]), str(row[1]), bool(row[6])
        if reject:
            sig_pairs.add(frozenset({g1, g2}))

    # グループ平均（降順）
    means = df.groupby(group_col)[value_col].mean()
    sorted_groups = means.sort_values(ascending=False).index.tolist()
    cld = compact_letter_display(sig_pairs, sorted_groups)

    # ペアごとの詳細結果
    result_df = pd.DataFrame(data=data, columns=res.summary().data[0])

    # グループ別サマリー
    summary_df = (
        df.groupby(group_col)[value_col]
        .agg(平均値='mean', 標準偏差='std', サンプル数='count')
        .round(2)
        .reset_index()
    )
    summary_df['有意差ラベル (CLD)'] = summary_df[group_col].map(cld)

    return res, result_df, summary_df, cld


def run_dunnett(df: pd.DataFrame, group_col: str, value_col: str, control_group: str):
    """Dunnett 検定を実行"""
    groups = df[group_col].unique().tolist()
    treat_groups = [g for g in groups if g != control_group]
    treat_data = [df[df[group_col] == g][value_col].dropna().values for g in treat_groups]
    control_data = df[df[group_col] == control_group][value_col].dropna().values

    res = dunnett(*treat_data, control=control_data)

    def get_stars(p: float) -> str:
        if p < 0.001: return "***"
        if p < 0.01:  return "**"
        if p < 0.05:  return "*"
        return "ns"

    result_df = pd.DataFrame({
        '処理群': treat_groups,
        '比較': [f'{g} vs {control_group}' for g in treat_groups],
        '統計量': np.round(res.statistic, 3),
        'p値': np.round(res.pvalue, 4),
        '有意差 (α=0.05)': ['Yes' if p < 0.05 else 'No' for p in res.pvalue],
        '判定': [get_stars(p) for p in res.pvalue]
    })

    stars = {control_group: "(対照)"}
    for g, p in zip(treat_groups, res.pvalue):
        stars[g] = get_stars(p)

    return res, result_df, stars


def power_curve(effect_size: float, n_groups: int, alpha: float = 0.05):
    """Cohen's f に基づく ANOVA の検出力曲線を計算"""
    analysis = FTestAnovaPower()
    n_range = np.arange(3, 51)
    powers = []
    for n in n_range:
        try:
            pwr = analysis.power(
                effect_size=effect_size,
                nobs=n * n_groups,
                alpha=alpha,
                k_groups=n_groups
            )
            powers.append(pwr)
        except Exception:
            powers.append(np.nan)
    return n_range, np.array(powers)


# ============================================================
# サンプルデータ（ジャガイモ品種試験）
# ============================================================
def load_sample_data() -> pd.DataFrame:
    np.random.seed(42)
    data = {
        'Group': (
            ['対照品種（農林1号）'] * 20 +
            ['品種A（早生）']       * 20 +
            ['品種B（多収）']       * 20 +
            ['品種C（加工用）']     * 20
        ),
        'Value': np.concatenate([
            np.random.normal(28, 3.0, 20),  # 対照: 収量 28 t/ha
            np.random.normal(29, 3.0, 20),  # A: 差が小さい
            np.random.normal(35, 3.0, 20),  # B: 明確な差
            np.random.normal(36, 3.0, 20),  # C: 明確な差
        ])
    }
    return pd.DataFrame(data)


# ============================================================
# 解説セクション
# ============================================================
with st.expander("📖 多重比較検定とは？（クリックして展開）", expanded=False):
    st.markdown("""
    3つ以上のグループ間で平均値の差を比べる際、t検定を繰り返すと
    **第一種の過誤（偽陽性）**の確率が上がります。これを防ぐのが**多重比較（Multiple Comparison）**です。
    """)
    col1, col2 = st.columns(2)
    with col1:
        st.info("""
        **Tukey（テューキー）検定**
        - 目的: 全ペア総当たり比較
        - 例: A vs B、B vs C、A vs C
        - 適用: どのグループ間に差があるか全体を把握したい
        - 比較回数が多い → 有意差基準が厳しい
        """)
    with col2:
        st.success("""
        **Dunnett（ダネット）検定**
        - 目的: 対照群 vs 各処理群のみ
        - 例: 対照 vs A、対照 vs B
        - 適用: 処理群同士の比較が不要な場合
        - 比較回数が少ない → **検出力が高い**
        """)

    st.markdown("#### 🔀 検定の選択フロー")
    st.code(
        "処理群同士の比較も必要？\n"
        "├── Yes → Tukey 検定\n"
        "└── No  → 対照群との比較のみ → Dunnett 検定（推奨）",
        language=None
    )

st.divider()

# ============================================================
# サイドバー
# ============================================================
st.sidebar.header("📥 データ入力と設定")

data_source = st.sidebar.radio("データの入力方法", ["サンプルデータを使用", "Excelからコピペ"])

if data_source == "Excelからコピペ":
    st.sidebar.write("Excelの表を**見出し（列名）も含めて**コピーし、下の枠に貼り付けてください。")
    pasted_text = st.sidebar.text_area(
        "ここにペースト", height=150,
        placeholder="Group\tValue\n対照\t10.5\n処理A\t11.2\n..."
    )
    if pasted_text:
        try:
            # sep=None, engine='python' でタブ・カンマ・スペース区切りを自動判定
            df = pd.read_csv(io.StringIO(pasted_text), sep=None, engine='python')
            st.sidebar.success(f"✅ {len(df)} 行を読み込みました")
        except Exception as e:
            st.sidebar.error(f"読み込みエラー: {e}")
            df = load_sample_data()
    else:
        st.sidebar.info("データを貼り付けると反映されます。")
        df = load_sample_data()
else:
    df = load_sample_data()

st.sidebar.divider()

# 列選択
group_col = st.sidebar.selectbox("グループ列", df.columns, index=0)
value_col = st.sidebar.selectbox("数値列", df.columns, index=min(1, len(df.columns) - 1))

st.sidebar.divider()

# 検定種類
test_type = st.sidebar.radio("使用する検定", ["Tukey検定 (総当たり)", "Dunnett検定 (対照群と比較)"])

# 対照群選択は Dunnett 選択時のみ表示
control_group = None
if test_type == "Dunnett検定 (対照群と比較)":
    available_groups = df[group_col].unique().tolist()
    control_group = st.sidebar.selectbox("対照群（コントロール）を選択", available_groups)

st.sidebar.divider()

display_mode     = st.sidebar.radio("結果の表示形式", ["📊 グラフ", "📋 テーブル"])
show_assumptions = st.sidebar.checkbox("前提条件検定を表示（Levene・Shapiro-Wilk）", value=True)
show_power       = st.sidebar.checkbox("検出力（Power）曲線を表示", value=False)

# ============================================================
# データプレビュー
# ============================================================
with st.expander("現在のデータを確認する"):
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"全 {len(df)} 行 ／ グループ数: {df[group_col].nunique()}")

# ============================================================
# 前提条件検定
# ============================================================
if show_assumptions:
    st.subheader("🔍 前提条件の検定")

    with st.expander("📖 なぜ前提条件を確認するのか？", expanded=False):
        st.markdown("""
        Tukey 検定・Dunnett 検定はいずれも **ANOVA（分散分析）を前提**とする手法です。
        ANOVA が有効であるためには、以下の2つの前提条件を満たす必要があります。
        """)
        col_desc1, col_desc2 = st.columns(2)
        with col_desc1:
            st.info("""
            **① 等分散性（Homogeneity of Variance）**

            全グループの母分散が等しいという仮定です。

            **Levene（ルビーン）検定**でこれを確認します。
            - 帰無仮説 H₀: 全グループの分散は等しい
            - **p ≥ 0.05 → 等分散を仮定できる**（H₀ を棄却しない）
            - p < 0.05 → 分散が異なる可能性あり

            等分散性が成り立たない場合、通常の ANOVA ではなく
            **Welch の ANOVA** の使用を検討してください。

            > **なぜ Levene 検定か？**
            > 古くは Bartlett 検定が使われましたが、Bartlett は正規性からの
            > 逸脱に敏感（過検出）です。Levene は正規性に依存しないため
            > 農業試験データへの適用が安定しています。
            """)
        with col_desc2:
            st.success("""
            **② 正規性（Normality）**

            各グループのデータが正規分布に従うという仮定です。

            **Shapiro-Wilk（シャピロ・ウィルク）検定**で各群を個別に確認します。
            - 帰無仮説 H₀: データは正規分布に従う
            - **p ≥ 0.05 → 正規性を仮定できる**（H₀ を棄却しない）
            - p < 0.05 → 正規分布からの逸脱の可能性あり

            正規性が成り立たない場合は
            **Kruskal-Wallis 検定**（ノンパラメトリック）を検討してください。

            > **サンプルサイズと正規性の注意点**
            > n が小さい（< 10）と検出力が低く「OK」と判定されやすい。
            > n が大きい（> 50）と微小な逸脱でも「NG」になりやすい。
            > 箱ひげ図による視覚的確認と合わせて判断することを推奨します。
            """)

        st.markdown("""
        #### 前提条件違反時の対応フロー
        ```
        等分散性 OK かつ 正規性 OK → Tukey / Dunnett をそのまま使用
        等分散性 NG               → Welch の ANOVA + Games-Howell 検定
        正規性 NG                 → Kruskal-Wallis 検定 + Steel-Dwass 検定
        ```
        """)

    try:
        stat_lev, p_lev, shapiro_df = run_assumption_tests(df, group_col, value_col)

        col_lev, col_shap = st.columns(2)
        with col_lev:
            st.markdown("**① 等分散性: Levene 検定**")
            st.metric("p値", f"{p_lev:.4f}")
            if p_lev >= 0.05:
                st.success("✅ 等分散性が仮定できます（p ≥ 0.05）")
            else:
                st.warning("⚠️ 等分散性が仮定できません（p < 0.05）。Welch の ANOVA も検討してください。")

        with col_shap:
            st.markdown("**② 正規性: Shapiro-Wilk 検定（各群）**")
            st.dataframe(shapiro_df, use_container_width=True, hide_index=True)
            if (shapiro_df['正規性'] == '⚠️ 要確認').any():
                st.warning("⚠️ 一部の群で正規性が確認できません。Kruskal-Wallis 検定も検討してください。")
            else:
                st.success("✅ 全群で正規性が仮定できます（p ≥ 0.05）")
    except Exception as e:
        st.error(f"前提条件検定でエラー: {e}")

    st.divider()

# ============================================================
# 統計解析
# ============================================================
st.header(f"📊 解析結果: {test_type}")

try:
    if test_type == "Tukey検定 (総当たり)":
        res, result_df, summary_df, display_labels = run_tukey(df, group_col, value_col)
    else:
        if control_group is None:
            st.warning("対照群を選択してください。")
            st.stop()
        res, result_df, display_labels = run_dunnett(df, group_col, value_col, control_group)

    # ----------------------------------------------------------
    # グラフ表示
    # ----------------------------------------------------------
    if display_mode == "📊 グラフ":
        st.write("箱ひげ図にデータ分布と検定ラベルを重ねて表示します。")

        # x 軸ラベルに n= を付加
        group_counts = df.groupby(group_col).size().to_dict()
        category_order = sorted(df[group_col].unique())
        x_label_map = {g: f"{g}<br>(n={group_counts[g]})" for g in category_order}

        df_plot = df.copy()
        df_plot['グループ（サンプル数）'] = df_plot[group_col].map(x_label_map)

        fig = px.box(
            df_plot,
            x='グループ（サンプル数）',
            y=value_col,
            color='グループ（サンプル数）',
            points="all",
            category_orders={'グループ（サンプル数）': [x_label_map[g] for g in category_order]}
        )

        max_val = df[value_col].max()
        for g in category_order:
            label = display_labels.get(g, '')
            is_significant = '*' in label
            fig.add_annotation(
                x=x_label_map[g],
                y=max_val * 1.09,
                text=f"<b>{label}</b>",
                showarrow=False,
                font=dict(size=16, color="crimson" if is_significant else "#333333")
            )

        fig.update_layout(showlegend=False, height=500)
        st.plotly_chart(fig, use_container_width=True)

        if test_type == "Tukey検定 (総当たり)":
            st.caption("※ 異なるアルファベット間には有意差あり（Compact Letter Display: CLD）")
        else:
            st.caption("***: p < 0.001 ／ **: p < 0.01 ／ *: p < 0.05 ／ ns: 有意差なし")

    # ----------------------------------------------------------
    # テーブル表示
    # ----------------------------------------------------------
    elif display_mode == "📋 テーブル":
        if test_type == "Tukey検定 (総当たり)":
            st.write("#### グループ別サマリー（CLD付き）")
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            st.write("#### ペアごとの比較詳細")
            st.dataframe(result_df, use_container_width=True, hide_index=True)
        else:
            st.dataframe(result_df, use_container_width=True, hide_index=True)

        st.info("💡 p値 < 0.05 → 有意差あり（Yes）")

        # CSVダウンロード
        csv_bytes = result_df.to_csv(index=False).encode('utf-8-sig')
        filename = "tukey_results.csv" if "Tukey" in test_type else "dunnett_results.csv"
        st.download_button(
            label="📥 結果を CSV でダウンロード",
            data=csv_bytes,
            file_name=filename,
            mime='text/csv'
        )

    # ----------------------------------------------------------
    # 検出力曲線
    # ----------------------------------------------------------
    if show_power:
        st.divider()
        st.subheader("📈 検出力（Power）曲線")
        st.write("現在のデータから推定した効果量に基づき、サンプルサイズ vs 検出力の関係を示します。")
        try:
            group_means = df.groupby(group_col)[value_col].mean()
            grand_mean  = df[value_col].mean()
            n_groups    = df[group_col].nunique()
            sigma_m     = np.sqrt(np.mean((group_means - grand_mean) ** 2))
            sigma_w     = np.sqrt(df.groupby(group_col)[value_col].var().mean())
            effect_f    = sigma_m / sigma_w if sigma_w > 0 else 0.25

            n_range, powers = power_curve(effect_f, n_groups)
            current_n = df.groupby(group_col).size().mean()

            fig_pwr = go.Figure()
            fig_pwr.add_trace(go.Scatter(
                x=n_range, y=powers, mode='lines',
                name='検出力',
                line=dict(color='steelblue', width=2)
            ))
            fig_pwr.add_hline(
                y=0.8, line_dash='dash', line_color='red',
                annotation_text='目標 Power = 0.80'
            )
            fig_pwr.add_vline(
                x=current_n, line_dash='dot', line_color='green',
                annotation_text=f'現在 n ≈ {current_n:.0f}'
            )
            fig_pwr.update_layout(
                xaxis_title='1群あたりのサンプルサイズ (n)',
                yaxis_title='検出力 (Power)',
                height=350,
                yaxis=dict(range=[0, 1.05])
            )
            st.plotly_chart(fig_pwr, use_container_width=True)
            st.caption(f"推定効果量 Cohen's f = {effect_f:.3f}")

        except Exception as e:
            st.warning(f"検出力計算でエラー: {e}")

except Exception as e:
    st.error(f"解析中にエラーが発生しました: {e}")
    st.info("グループ列・数値列の選択、データの形式を確認してください。")