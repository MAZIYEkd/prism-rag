export type Language = 'en' | 'zh' | 'ja';

export interface UITranslations {
  heroBadge: string;
  heroTitle: string;
  heroSubtitle: string;
  githubRepo: string;
  addCustomDocBtn: string;
  benchmarkStripTitle: string;
  metricHybridNdcg: string;
  metricVsBm25: string;
  metricVsDense: string;
  metricMrr: string;
  metricClaimF1: string;
  querySectionTitle: string;
  queryInputPlaceholder: string;
  curatedQueriesLabel: string;
  categoryExact: string;
  categoryParaphrase: string;
  categoryCjk: string;
  tokenizedOutputLabel: string;
  noTokensMsg: string;
  activeConceptsLabel: string;
  noConceptsMsg: string;
  tuningPanelTitle: string;
  rrfKLabel: string;
  rrfKHint: string;
  mmrLambdaLabel: string;
  mmrLambdaHint: string;
  bm25WeightLabel: string;
  denseWeightLabel: string;
  proximityRerankLabel: string;
  topKLabel: string;
  ablationSectionTitle: string;
  ablationSectionSubtitle: string;
  colBm25Title: string;
  colBm25Sub: string;
  colDenseTitle: string;
  colDenseSub: string;
  colHybridTitle: string;
  colHybridSub: string;
  noHitsBm25: string;
  noHitsGeneric: string;
  rrfFormulaHeader: string;
  rerankBoostLabel: string;
  sparseRankLabel: string;
  denseRankLabel: string;
  unrankedLabel: string;
  termContribLabel: string;
  conceptMatchLabel: string;
  useTopChunksBtn: string;
  groundingSectionTitle: string;
  groundingSectionSubtitle: string;
  citedContextHeader: string;
  editableAnswerHeader: string;
  injectHallucinationBtn: string;
  resetGroundedBtn: string;
  faithfulnessScoreLabel: string;
  claimsTotalLabel: string;
  claimsVerifiedLabel: string;
  claimsPartialLabel: string;
  claimsHallucinatedLabel: string;
  verdictVerified: string;
  verdictPartial: string;
  verdictHallucination: string;
  supportScoreLabel: string;
  unsupportedNumbersLabel: string;
  unsupportedEntitiesLabel: string;
  invalidCitationsLabel: string;
  matchedEvidenceLabel: string;
  corpusDrawerTitle: string;
  docsIndexedCount: string;
  modalTitle: string;
  modalSubtitle: string;
  fieldDocTitle: string;
  fieldDocTitlePlaceholder: string;
  fieldBreadcrumb: string;
  fieldBreadcrumbPlaceholder: string;
  fieldCategory: string;
  fieldDocBody: string;
  fieldDocBodyPlaceholder: string;
  modalCancel: string;
  modalSubmit: string;
  customBadge: string;
  footerNote: string;
}

export const TRANSLATIONS: Record<Language, UITranslations> = {
  en: {
    heroBadge: 'FLAGSHIP IR & FAITHFULNESS ENGINE · v1.0',
    heroTitle: 'Prism-RAG Hybrid RRF & Atomic Claim Grounding Workbench',
    heroSubtitle:
      'Live client-side ablation of Okapi BM25+ (k1=1.5, b=0.75, δ=0.5), 256-dim Multilingual Dense Cosine Vectors, and Reciprocal Rank Fusion + MMR Diversity Reranking with sentence-level citation hallucination verification.',
    githubRepo: 'GitHub Repo',
    addCustomDocBtn: '+ Add Custom Document',
    benchmarkStripTitle: 'Verified 24-Doc / 25-Query Suite Benchmark',
    metricHybridNdcg: 'Hybrid NDCG@5',
    metricVsBm25: 'vs BM25+ (0.7655)',
    metricVsDense: 'vs Dense (0.9224)',
    metricMrr: 'Hybrid MRR',
    metricClaimF1: 'Hallucination F1',
    querySectionTitle: '1. Multilingual & Code-Aware Query Explorer',
    queryInputPlaceholder:
      'Search camelCase identifiers, distributed systems paraphrases, or Chinese / Japanese technical queries...',
    curatedQueriesLabel: 'Curated Stress-Test Queries (Click to run live ablation):',
    categoryExact: 'Exact Identifier',
    categoryParaphrase: 'Zero-Overlap Paraphrase',
    categoryCjk: 'Multilingual CJK',
    tokenizedOutputLabel: 'Code + CJK Bigram Tokens',
    noTokensMsg: 'Enter a query to inspect stemmer & CJK bigram tokens',
    activeConceptsLabel: 'Activated Dense Subspaces',
    noConceptsMsg: 'Lexical / N-gram hash projection active',
    tuningPanelTitle: 'RRF Fusion & MMR Hyperparameters',
    rrfKLabel: 'RRF Constant k',
    rrfKHint: 'Lower k amplifies #1 rank dominance; k=60 stabilizes tail consensus',
    mmrLambdaLabel: 'MMR Diversity λ',
    mmrLambdaHint: 'λ=1.0 pure relevance · lower λ penalizes redundant near-duplicate chunks',
    bm25WeightLabel: 'Sparse BM25+ Weight',
    denseWeightLabel: 'Dense Cosine Weight',
    proximityRerankLabel: 'Lexical-Proximity Cross-Reranker',
    topKLabel: 'Top-K Window',
    ablationSectionTitle: '2. Live 3-Column Retrieval Ablation Comparator',
    ablationSectionSubtitle:
      'Compare single-modality failure modes side-by-side against Prism Hybrid RRF + Proximity Cross-Reranking + MMR.',
    colBm25Title: 'Sparse Okapi BM25+',
    colBm25Sub: 'k1=1.5 · b=0.75 · δ=0.5 lower-bound',
    colDenseTitle: 'Dense Vector Cosine',
    colDenseSub: '256-dim L2-Normalized Subspace',
    colHybridTitle: 'Prism Hybrid RRF + MMR',
    colHybridSub: 'Σ wᵢ/(k + rankᵢ) + Proximity Boost',
    noHitsBm25:
      '0 lexical hits — Zero shared tokens between query and corpus (classic sparse failure on cross-lingual CJK or zero-overlap paraphrases).',
    noHitsGeneric: 'No matching chunks retrieved for current query.',
    rrfFormulaHeader: 'Exact RRF Math',
    rerankBoostLabel: 'Prox Boost',
    sparseRankLabel: 'BM25',
    denseRankLabel: 'Dense',
    unrankedLabel: 'miss',
    termContribLabel: 'BM25+ Term Δ',
    conceptMatchLabel: 'Dense Concepts',
    useTopChunksBtn: 'Sync Top-3 Hybrid Chunks to Claim Inspector',
    groundingSectionTitle: '3. Interactive Atomic Claim Hallucination Inspector',
    groundingSectionSubtitle:
      'Edit the cited RAG response below or inject an adversarial hallucination. Every atomic sentence is decomposed and checked for numerical fabrication, unverified symbols, polarity inversion, and phantom [n] citations.',
    citedContextHeader: 'Active Retrieved Context Chunks ([1] – [3])',
    editableAnswerHeader: 'Editable Cited LLM Answer (Live Verification)',
    injectHallucinationBtn: '⚡ Inject Fake Hallucinated Claim',
    resetGroundedBtn: '↺ Reset Grounded Answer',
    faithfulnessScoreLabel: 'Calibrated Faithfulness',
    claimsTotalLabel: 'Atomic Claims',
    claimsVerifiedLabel: 'Verified',
    claimsPartialLabel: 'Partial',
    claimsHallucinatedLabel: 'Hallucination Risk',
    verdictVerified: 'VERIFIED',
    verdictPartial: 'PARTIALLY SUPPORTED',
    verdictHallucination: 'UNSUPPORTED HALLUCINATION RISK',
    supportScoreLabel: 'Entailment',
    unsupportedNumbersLabel: 'Unverified Numbers',
    unsupportedEntitiesLabel: 'Unverified Entities',
    invalidCitationsLabel: 'Phantom Citations',
    matchedEvidenceLabel: 'Cited Evidence',
    corpusDrawerTitle: 'Indexed Technical Knowledge Corpus',
    docsIndexedCount: 'documents indexed in live browser memory',
    modalTitle: 'Index Custom Technical Document',
    modalSubtitle:
      'Immediately tokenizes and embeds your document into both the client-side Okapi BM25+ inverted index and 256-dim Dense Vector store.',
    fieldDocTitle: 'Document Title',
    fieldDocTitlePlaceholder: 'e.g., CockroachDB Hybrid Logical Clocks (HLC) & Causal Reads',
    fieldBreadcrumb: 'Section Breadcrumb',
    fieldBreadcrumbPlaceholder: 'e.g., Distributed Databases > Time > HLC',
    fieldCategory: 'Domain Category',
    fieldDocBody: 'Technical Content (Markdown / Code Identifiers / EN-ZH-JA)',
    fieldDocBodyPlaceholder:
      'Paste technical prose with exact identifiers (e.g., maxClockOffsetMs=250ms) and quantitative metrics to test retrieval and claim grounding...',
    modalCancel: 'Cancel',
    modalSubmit: 'Index Document Live',
    customBadge: 'CUSTOM',
    footerNote:
      'Prism-RAG executes 100% deterministically in-browser (TypeScript engine) with full parity against the Python FastAPI backend (25/25 pytest suite).',
  },
  zh: {
    heroBadge: '旗舰级混合检索与事实验证引擎 · v1.0',
    heroTitle: 'Prism-RAG 混合倒数排序融合 (RRF) 与原子声明幻觉检测工作台',
    heroSubtitle:
      '浏览器端实时消融对比：稀疏 Okapi BM25+ (k1=1.5, b=0.75, δ=0.5)、256维多语言稠密余弦向量、以及 RRF 融合 + MMR 多样性重排，并支持逐句引用级幻觉与数值伪造检测。',
    githubRepo: 'GitHub 源码',
    addCustomDocBtn: '+ 添加自定义文档',
    benchmarkStripTitle: '实测 24篇文档 / 25条多语言查询基准指标',
    metricHybridNdcg: '混合检索 NDCG@5',
    metricVsBm25: '对比 BM25+ (0.7655)',
    metricVsDense: '对比稠密检索 (0.9224)',
    metricMrr: '混合检索 MRR',
    metricClaimF1: '幻觉检测 F1',
    querySectionTitle: '1. 多语言与代码感知检索探针',
    queryInputPlaceholder: '输入 camelCase 代码符号、分布式系统同义改写、或中/日文跨语言技术查询...',
    curatedQueriesLabel: '精选高难度压测查询（点击实时运行三列消融对比）：',
    categoryExact: '精确代码标识符',
    categoryParaphrase: '零词重叠语义改写',
    categoryCjk: '中日跨语言检索',
    tokenizedOutputLabel: '代码切分 + 中日双字组 (Bigram) 分词结果',
    noTokensMsg: '输入查询以查看词干提取与 CJK 双字组分词',
    activeConceptsLabel: '激活的稠密语义子空间',
    noConceptsMsg: '当前使用词法与字符 N-gram 哈希投影',
    tuningPanelTitle: 'RRF 融合与 MMR 超参数实时调节',
    rrfKLabel: 'RRF 平滑常数 k',
    rrfKHint: '较小的 k 放大第1名权重；k=60 增强多路共识稳定性',
    mmrLambdaLabel: 'MMR 多样性系数 λ',
    mmrLambdaHint: 'λ=1.0 纯相关性排序 · 调低 λ 自动抑制高度重复的上下文块',
    bm25WeightLabel: '稀疏 BM25+ 权重',
    denseWeightLabel: '稠密向量余弦权重',
    proximityRerankLabel: '词距紧密度交叉重排 (Proximity Rerank)',
    topKLabel: '返回 Top-K 数量',
    ablationSectionTitle: '2. 实时三列检索消融对比器 (Ablation Comparator)',
    ablationSectionSubtitle:
      '直观对比单一模态检索在代码符号或跨语言场景下的失效模式，以及 Prism Hybrid RRF + MMR 的融合增益与排名跃升。',
    colBm25Title: '稀疏 Okapi BM25+',
    colBm25Sub: 'k1=1.5 · b=0.75 · δ=0.5 下界补偿',
    colDenseTitle: '稠密向量余弦检索',
    colDenseSub: '256维 L2 归一化跨语言语义空间',
    colHybridTitle: 'Prism 混合 RRF + MMR',
    colHybridSub: 'Σ wᵢ/(k + rankᵢ) + 词距紧密度增益',
    noHitsBm25:
      '0 条词法命中 —— 查询与英文语料无共享词元（稀疏检索在纯中文/日文跨语言或零词重叠改写下的典型召回盲区）。',
    noHitsGeneric: '当前查询未检索到匹配文档。',
    rrfFormulaHeader: 'RRF 精确计算分解',
    rerankBoostLabel: '紧密度增益',
    sparseRankLabel: 'BM25排名',
    denseRankLabel: '稠密排名',
    unrankedLabel: '未命中',
    termContribLabel: 'BM25+ 词项贡献',
    conceptMatchLabel: '匹配语义簇',
    useTopChunksBtn: '将 Top-3 混合检索块同步至下方声明验证器',
    groundingSectionTitle: '3. 交互式原子声明引用与幻觉检测器',
    groundingSectionSubtitle:
      '自由编辑下方带 [1][2] 引用的回答，或点击“注入伪造幻觉声明”。引擎将逐句拆解原子命题，实时核查数值篡改、未证实技术实体、极性反转与幽灵引用。',
    citedContextHeader: '当前引用的检索证据块 ([1] – [3])',
    editableAnswerHeader: '可编辑的带引用生成回答（实时事实验证）',
    injectHallucinationBtn: '⚡ 注入伪造幻觉声明',
    resetGroundedBtn: '↺ 重置为忠实回答',
    faithfulnessScoreLabel: '校准忠实度得分',
    claimsTotalLabel: '原子声明总数',
    claimsVerifiedLabel: '已证实',
    claimsPartialLabel: '部分支持',
    claimsHallucinatedLabel: '高幻觉风险',
    verdictVerified: 'VERIFIED · 证据确凿',
    verdictPartial: 'PARTIAL · 部分支持/缺引用',
    verdictHallucination: 'UNSUPPORTED HALLUCINATION RISK · 幻觉风险',
    supportScoreLabel: '蕴含度',
    unsupportedNumbersLabel: '未证实数值/指标',
    unsupportedEntitiesLabel: '未证实技术实体',
    invalidCitationsLabel: '幽灵引用编号',
    matchedEvidenceLabel: '对应源文档证据',
    corpusDrawerTitle: '内存索引技术知识库总览',
    docsIndexedCount: '篇技术架构文档已实时构建双模态索引',
    modalTitle: '实时索引自定义技术文档',
    modalSubtitle: '提交后立即在浏览器端完成代码感知分词、BM25+ 倒排索引更新及 256 维稠密语义向量嵌入。',
    fieldDocTitle: '文档标题',
    fieldDocTitlePlaceholder: '例如：CockroachDB 混合逻辑时钟 (HLC) 与因果一致性读',
    fieldBreadcrumb: '结构化面包屑路径',
    fieldBreadcrumbPlaceholder: '例如：Distributed Databases > Time > HLC',
    fieldCategory: '技术领域分类',
    fieldDocBody: '技术正文（支持代码标识符、定量参数及中/英/日文）',
    fieldDocBodyPlaceholder: '粘贴包含具体配置参数（如 maxClockOffsetMs=250ms）与定量指标的技术文本，即刻测试混合检索与幻觉核查...',
    modalCancel: '取消',
    modalSubmit: '立即构建双索引',
    customBadge: '自定义',
    footerNote:
      'Prism-RAG 前端内置完整 TypeScript 双模态检索引擎，与 Python FastAPI 后端（25/25 单元测试全通过）保持严格算法等价。',
  },
  ja: {
    heroBadge: 'フラッグシップ IR & 根拠検証エンジン · v1.0',
    heroTitle: 'Prism-RAG ハイブリッド RRF & アトミック主張グラウンディング検証台',
    heroSubtitle:
      'Okapi BM25+ (k1=1.5, b=0.75, δ=0.5)、256次元多言語密ベクトル余弦検索、および Reciprocal Rank Fusion + MMR 多様性リランキングをブラウザ上でリアルタイム比較・検証。',
    githubRepo: 'GitHub リポジトリ',
    addCustomDocBtn: '+ カスタム文書を追加',
    benchmarkStripTitle: '実証済み 24文書 / 25クエリ ベンチマーク成績',
    metricHybridNdcg: 'Hybrid NDCG@5',
    metricVsBm25: '対 BM25+ (0.7655)',
    metricVsDense: '対 密ベクトル (0.9224)',
    metricMrr: 'Hybrid MRR',
    metricClaimF1: 'ハルシネーション検出 F1',
    querySectionTitle: '1. 多言語・コード識別子対応クエリエクスプローラー',
    queryInputPlaceholder: 'camelCase 識別子、英語パラフレーズ、または日本語・中国語の技術クエリを入力...',
    curatedQueriesLabel: '厳選ストレステストクエリ（クリックで3列アブレーション実行）：',
    categoryExact: '厳密コード識別子',
    categoryParaphrase: '語彙重複ゼロ言い換え',
    categoryCjk: '多言語 CJK クエリ',
    tokenizedOutputLabel: 'コード分割 + CJK バイグラムトークン',
    noTokensMsg: 'クエリを入力するとトークン化結果が表示されます',
    activeConceptsLabel: '活性化された密意味サブスペース',
    noConceptsMsg: '語彙 / 文字 N-gram ハッシュ射影が有効',
    tuningPanelTitle: 'RRF 融合 & MMR ハイパーパラメータ調整',
    rrfKLabel: 'RRF 定数 k',
    rrfKHint: '小さい k は1位の影響を強調し、k=60 は複数ランキングの合意を安定化',
    mmrLambdaLabel: 'MMR 多様性 λ',
    mmrLambdaHint: 'λ=1.0 は純粋な関連度順 · λ を下げると重複チャンクを抑制',
    bm25WeightLabel: '疎検索 BM25+ 重み',
    denseWeightLabel: '密ベクトル余弦 重み',
    proximityRerankLabel: '語彙近接クロスリランカー (Proximity Rerank)',
    topKLabel: 'Top-K 件数',
    ablationSectionTitle: '2. リアルタイム 3列検索アブレーション比較器',
    ablationSectionSubtitle:
      '単一モダリティ検索の弱点（未登録識別子や言語間ギャップ）と、Prism Hybrid RRF + MMR による順位改善を並列比較します。',
    colBm25Title: '疎検索 Okapi BM25+',
    colBm25Sub: 'k1=1.5 · b=0.75 · δ=0.5 下限補正',
    colDenseTitle: '密ベクトル余弦検索',
    colDenseSub: '256次元 L2正規化 意味空間',
    colHybridTitle: 'Prism Hybrid RRF + MMR',
    colHybridSub: 'Σ wᵢ/(k + rankᵢ) + 近接ブースト',
    noHitsBm25:
      '語彙ヒット 0件 — クエリと英語コーパス間に共通トークンがありません（言語横断 CJK クエリにおける疎検索の典型的限界）。',
    noHitsGeneric: '一致するチャンクが見つかりませんでした。',
    rrfFormulaHeader: 'RRF スコア内訳',
    rerankBoostLabel: '近接ブースト',
    sparseRankLabel: 'BM25順位',
    denseRankLabel: '密検索順位',
    unrankedLabel: '圏外',
    termContribLabel: 'BM25+ 語彙寄与',
    conceptMatchLabel: '一致概念クラスタ',
    useTopChunksBtn: '上位3件のチャンクを根拠検証インスペクタに同期',
    groundingSectionTitle: '3. アトミック主張・ハルシネーション検証インスペクタ',
    groundingSectionSubtitle:
      '引用付き回答 [1][2] を直接編集するか、「偽のハルシネーション主張を注入」をクリックしてください。文単位で数値捏造・未検証シンボル・極性反転・架空引用を即座に判定します。',
    citedContextHeader: '参照中の検索コンテキストチャンク ([1] – [3])',
    editableAnswerHeader: '編集可能な引用付き回答（リアルタイム検証）',
    injectHallucinationBtn: '⚡ 偽のハルシネーション主張を注入',
    resetGroundedBtn: '↺ 正確な回答にリセット',
    faithfulnessScoreLabel: '忠実度スコア (Faithfulness)',
    claimsTotalLabel: '主張総数',
    claimsVerifiedLabel: '検証済み',
    claimsPartialLabel: '部分支持',
    claimsHallucinatedLabel: 'ハルシネーション危険',
    verdictVerified: 'VERIFIED · 根拠確認済',
    verdictPartial: 'PARTIALLY SUPPORTED · 部分支持',
    verdictHallucination: 'UNSUPPORTED HALLUCINATION RISK · 捏造リスク',
    supportScoreLabel: '含意スコア',
    unsupportedNumbersLabel: '未裏付けの数値',
    unsupportedEntitiesLabel: '未裏付けの技術用語',
    invalidCitationsLabel: '存在しない引用番号',
    matchedEvidenceLabel: '照合された根拠文',
    corpusDrawerTitle: 'インデックス済み技術知識コーパス一覧',
    docsIndexedCount: '件の技術文書がブラウザメモリ上でインデックス済み',
    modalTitle: 'カスタム技術文書のライブインデックス追加',
    modalSubtitle: '送信すると即座にトークン化され、クライアント側の Okapi BM25+ と 256次元密ベクトル空間の双方に登録されます。',
    fieldDocTitle: '文書タイトル',
    fieldDocTitlePlaceholder: '例: CockroachDB Hybrid Logical Clocks (HLC) と因果一貫性読み取り',
    fieldBreadcrumb: 'セクションパンくずリスト',
    fieldBreadcrumbPlaceholder: '例: Distributed Databases > Time > HLC',
    fieldCategory: '技術カテゴリ',
    fieldDocBody: '本文（コード識別子・定量メトリクス・日/英/中テキスト対応）',
    fieldDocBodyPlaceholder: '識別子（例: maxClockOffsetMs=250ms）や数値を含む技術テキストを入力し、検索と根拠検証をテスト...',
    modalCancel: 'キャンセル',
    modalSubmit: 'ライブインデックスに追加',
    customBadge: 'カスタム',
    footerNote:
      'Prism-RAG はブラウザ内の TypeScript エンジンで100%決定論的に動作し、Python FastAPI バックエンド（pytest 25/25 合格）と完全なアルゴリズム互換性を持ちます。',
  },
};
