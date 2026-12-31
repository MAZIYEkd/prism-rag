export type Language = 'en' | 'zh' | 'ja';

export interface UITranslations {
  themeToLight: string;
  themeToDark: string;
  githubRepo: string;
  heroTitle: string;
  heroSubtitle: string;
  heroMeta: string;
  addCustomDocBtn: string;
  methodologyLabel: string;
  methodologyBody: string;
  evidenceLink: string;
  metricScifact: string;
  metricScifactOthers: string;
  metricJsquad: string;
  metricJsquadOthers: string;
  metricOwn: string;
  metricOwnNote: string;
  metricClaim: string;
  metricClaimNote: string;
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
  topKOption: string;
  ablationSectionTitle: string;
  ablationSectionSubtitle: string;
  colBm25Title: string;
  colBm25Sub: string;
  colDenseTitle: string;
  colDenseSub: string;
  colHybridTitle: string;
  colHybridSub: string;
  hitsLabel: string;
  expectedBadge: string;
  noHitsBm25: string;
  noHitsGeneric: string;
  rrfFormulaHeader: string;
  sparseRankLabel: string;
  denseRankLabel: string;
  unrankedLabel: string;
  newVsLabel: string;
  promotedTitle: string;
  rescuedTitle: string;
  useTopChunksBtn: string;
  groundingSectionTitle: string;
  groundingSectionSubtitle: string;
  citedContextHeader: string;
  editableAnswerHeader: string;
  injectHallucinationBtn: string;
  resetGroundedBtn: string;
  faithfulnessScoreLabel: string;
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
  inspectAllBtn: string;
  collapseBtn: string;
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
  closeLabel: string;
  customBadge: string;
  footerLeft: string;
  footerRight: string;
}

export const TRANSLATIONS: Record<Language, UITranslations> = {
  en: {
    themeToLight: 'Switch to light mode',
    themeToDark: 'Switch to dark mode',
    githubRepo: 'Source',
    heroTitle: 'Prism-RAG',
    heroSubtitle:
      'Side-by-side inspection of Okapi BM25+ (k1=1.5, b=0.75, δ=0.5), 256-dim cosine vector scoring, Reciprocal Rank Fusion (RRF) with MMR diversity reranking, and sentence-level citation verification.',
    heroMeta: 'Python backend + deterministic in-browser TypeScript port',
    addCustomDocBtn: 'Add document',
    methodologyLabel: 'Methodology',
    methodologyBody:
      'The live index runs Okapi BM25+ and a hashed vector stand-in (not a neural embedding model) over 16 documents, in your browser and without API keys. The figures above were re-tested on 2026-12-31. On public data plain keyword search ranks better than the hybrid, because the vector side is only a stand-in.',
    evidenceLink: 'Scripts and results',
    metricScifact: 'SciFact, keyword NDCG@10',
    metricScifactOthers: 'Hybrid 0.574, vector 0.284',
    metricJsquad: 'JSQuAD (Japanese), keyword NDCG@10',
    metricJsquadOthers: 'Hybrid 0.893, vector 0.796',
    metricOwn: 'My own 25 queries, hybrid NDCG@5',
    metricOwnNote: 'Keyword 0.766. Small, self-made set',
    metricClaim: 'Claim checker, balanced accuracy',
    metricClaimNote: '209 SciFact pairs. 0.50 is chance',
    querySectionTitle: 'Query & fusion parameters',
    queryInputPlaceholder:
      'Search camelCase identifiers, paraphrases, or Chinese / Japanese queries...',
    curatedQueriesLabel: 'Preset stress-test queries',
    categoryExact: 'Exact',
    categoryParaphrase: 'Paraphrase',
    categoryCjk: 'CJK',
    tokenizedOutputLabel: 'Code + CJK bigram tokens',
    noTokensMsg: 'Enter a query to inspect stemmed and CJK bigram tokens.',
    activeConceptsLabel: 'Matched concept buckets',
    noConceptsMsg: 'No predefined concept bucket matched; using hashed token projection.',
    tuningPanelTitle: 'RRF & MMR controls',
    rrfKLabel: 'RRF constant k',
    rrfKHint: 'Lower k boosts rank-1 hits; k=60 smooths rank disagreement across lists.',
    mmrLambdaLabel: 'MMR diversity λ',
    mmrLambdaHint: 'λ=1.0 ranks purely by relevance; lower values penalize near-duplicates.',
    bm25WeightLabel: 'BM25+ weight',
    denseWeightLabel: 'Vector weight',
    proximityRerankLabel: 'Lexical proximity rerank',
    topKLabel: 'Top-K',
    topKOption: 'Top',
    ablationSectionTitle: 'Retrieval ablation',
    ablationSectionSubtitle:
      'Compare sparse lexical matching and offline vector scoring against RRF fusion with proximity reranking and MMR.',
    colBm25Title: 'Okapi BM25+',
    colBm25Sub: 'k1=1.5 · b=0.75 · δ=0.5',
    colDenseTitle: 'Offline vector cosine',
    colDenseSub: '256-dim L2-normalized stand-in',
    colHybridTitle: 'Hybrid RRF + MMR',
    colHybridSub: 'Σ wᵢ/(k + rankᵢ) + proximity',
    hitsLabel: 'hits',
    expectedBadge: 'Expected',
    noHitsBm25:
      'Zero lexical hits. No shared tokens between query and corpus (common failure on cross-lingual CJK queries or zero-overlap paraphrases).',
    noHitsGeneric: 'No matching chunks retrieved for this query.',
    rrfFormulaHeader: 'RRF',
    sparseRankLabel: 'BM25',
    denseRankLabel: 'Vec',
    unrankedLabel: 'miss',
    newVsLabel: 'new vs',
    promotedTitle: 'Promoted',
    rescuedTitle: 'Rescued from miss in',
    useTopChunksBtn: 'Sync top 3 chunks to inspector',
    groundingSectionTitle: 'Claim grounding inspector',
    groundingSectionSubtitle:
      'Edit the cited answer or append an unsupported claim. Each sentence is checked for unverified numbers, unknown technical symbols, polarity mismatches, and invalid [n] citations.',
    citedContextHeader: 'Retrieved source chunks ([1] – [3])',
    editableAnswerHeader: 'Editable cited response',
    injectHallucinationBtn: 'Inject unsupported claim',
    resetGroundedBtn: 'Reset grounded text',
    faithfulnessScoreLabel: 'Faithfulness score',
    claimsVerifiedLabel: 'Verified',
    claimsPartialLabel: 'Partial',
    claimsHallucinatedLabel: 'Unsupported',
    verdictVerified: 'Verified',
    verdictPartial: 'Partial',
    verdictHallucination: 'Unsupported',
    supportScoreLabel: 'Overlap',
    unsupportedNumbersLabel: 'Unverified number',
    unsupportedEntitiesLabel: 'Unverified symbol',
    invalidCitationsLabel: 'Missing citation',
    matchedEvidenceLabel: 'Evidence',
    corpusDrawerTitle: 'Browser corpus',
    docsIndexedCount: 'documents indexed in memory',
    inspectAllBtn: 'Show all',
    collapseBtn: 'Collapse',
    modalTitle: 'Add custom document',
    modalSubtitle:
      'Tokenizes and indexes your document in-browser for both BM25+ and the offline vector stand-in.',
    fieldDocTitle: 'Title',
    fieldDocTitlePlaceholder: 'e.g., CockroachDB Hybrid Logical Clocks (HLC)',
    fieldBreadcrumb: 'Section path',
    fieldBreadcrumbPlaceholder: 'e.g., Distributed Databases > Time > HLC',
    fieldCategory: 'Category',
    fieldDocBody: 'Content (EN / ZH / JA or code identifiers)',
    fieldDocBodyPlaceholder:
      'Paste technical text with exact identifiers (e.g., maxClockOffsetMs=250ms) and numbers to test retrieval and claim checking...',
    modalCancel: 'Cancel',
    modalSubmit: 'Index document',
    closeLabel: 'Close',
    customBadge: 'Custom',
    footerLeft: 'prism-rag · MA ZIYE (M.S. Student @ Kyushu University)',
    footerRight: 'Deterministic client-side demo · Python suite verified with pytest',
  },
  zh: {
    themeToLight: '切换到浅色模式',
    themeToDark: '切换到深色模式',
    githubRepo: '源码',
    heroTitle: 'Prism-RAG',
    heroSubtitle:
      '并排检视 Okapi BM25+ (k1=1.5, b=0.75, δ=0.5)、256 维余弦向量打分、倒数排序融合 (RRF) 与 MMR 多样性重排，以及逐句引用级事实核查。',
    heroMeta: 'Python 后端 + 确定性浏览器端 TypeScript 实现',
    addCustomDocBtn: '添加文档',
    methodologyLabel: '方法说明',
    methodologyBody:
      '页面上的索引在你的浏览器里运行，不需要 API 密钥：16 篇文档，用 Okapi BM25+ 和一个哈希向量替代方案（不是神经嵌入模型）。上面的数字是 2026-12-31 重新测的。在公开数据上，单纯的关键词检索比混合检索排得更好，因为向量这一侧只是替代品。',
    evidenceLink: '脚本与结果',
    metricScifact: 'SciFact，关键词 NDCG@10',
    metricScifactOthers: '混合 0.574，向量 0.284',
    metricJsquad: 'JSQuAD（日文），关键词 NDCG@10',
    metricJsquadOthers: '混合 0.893，向量 0.796',
    metricOwn: '自编 25 条查询，混合 NDCG@5',
    metricOwnNote: '关键词 0.766，样本小且自编',
    metricClaim: '论断核查，平衡准确率',
    metricClaimNote: '209 对 SciFact 样本，乱猜是 0.50',
    querySectionTitle: '查询与融合参数',
    queryInputPlaceholder: '输入 camelCase 标识符、同义改写或中/日文技术查询...',
    curatedQueriesLabel: '预设压测查询',
    categoryExact: '精确符号',
    categoryParaphrase: '同义改写',
    categoryCjk: '中日跨语言',
    tokenizedOutputLabel: '代码切分 + CJK 双字组分词',
    noTokensMsg: '输入查询以查看词干与 CJK 双字组分词。',
    activeConceptsLabel: '命中的概念分桶',
    noConceptsMsg: '未命中预设概念分桶，当前使用词项哈希投影。',
    tuningPanelTitle: 'RRF 与 MMR 控制',
    rrfKLabel: 'RRF 常数 k',
    rrfKHint: '较小的 k 放大排名第 1 的权重；k=60 平滑不同排序列表间的分歧。',
    mmrLambdaLabel: 'MMR 多样性 λ',
    mmrLambdaHint: 'λ=1.0 纯按相关性排序；降低 λ 会惩罚内容相近的重复结果。',
    bm25WeightLabel: 'BM25+ 权重',
    denseWeightLabel: '向量权重',
    proximityRerankLabel: '词距紧密度重排',
    topKLabel: 'Top-K',
    topKOption: '前',
    ablationSectionTitle: '检索消融对比',
    ablationSectionSubtitle:
      '将稀疏词法匹配、离线向量打分与 RRF + 词距重排 + MMR 融合结果并排对比。',
    colBm25Title: 'Okapi BM25+',
    colBm25Sub: 'k1=1.5 · b=0.75 · δ=0.5',
    colDenseTitle: '离线向量余弦',
    colDenseSub: '256 维 L2 归一化替代实现',
    colHybridTitle: '混合 RRF + MMR',
    colHybridSub: 'Σ wᵢ/(k + rankᵢ) + 词距',
    hitsLabel: '条',
    expectedBadge: '期望目标',
    noHitsBm25:
      '0 条词法命中。查询与语料无共享词元（稀疏检索在跨语言 CJK 或零重叠改写中的典型盲区）。',
    noHitsGeneric: '当前查询未匹配到文档块。',
    rrfFormulaHeader: 'RRF',
    sparseRankLabel: 'BM25',
    denseRankLabel: '向量',
    unrankedLabel: '未命中',
    newVsLabel: '新增于',
    promotedTitle: '排名提升',
    rescuedTitle: '从以下列表未命中中找回：',
    useTopChunksBtn: '同步前 3 块到核查器',
    groundingSectionTitle: '声明引用核查',
    groundingSectionSubtitle:
      '编辑下方带引用回答或注入一条无依据声明。每句话都会核查未证实数值、未知技术符号、极性反转及无效 [n] 引用。',
    citedContextHeader: '当前检索源文档块 ([1] – [3])',
    editableAnswerHeader: '可编辑带引用回答',
    injectHallucinationBtn: '注入无依据声明',
    resetGroundedBtn: '重置为忠实文本',
    faithfulnessScoreLabel: '忠实度得分',
    claimsVerifiedLabel: '已证实',
    claimsPartialLabel: '部分支持',
    claimsHallucinatedLabel: '无依据',
    verdictVerified: '已证实',
    verdictPartial: '部分支持',
    verdictHallucination: '无依据',
    supportScoreLabel: '重合度',
    unsupportedNumbersLabel: '未证实数值',
    unsupportedEntitiesLabel: '未证实符号',
    invalidCitationsLabel: '无效引用',
    matchedEvidenceLabel: '对应证据',
    corpusDrawerTitle: '浏览器语料库',
    docsIndexedCount: '篇文档已在内存中建索引',
    inspectAllBtn: '展开全部',
    collapseBtn: '收起',
    modalTitle: '添加自定义文档',
    modalSubtitle: '在浏览器端即时分词并写入 BM25+ 与离线向量替代索引。',
    fieldDocTitle: '标题',
    fieldDocTitlePlaceholder: '例如：CockroachDB 混合逻辑时钟 (HLC)',
    fieldBreadcrumb: '路径标签',
    fieldBreadcrumbPlaceholder: '例如：Distributed Databases > Time > HLC',
    fieldCategory: '分类',
    fieldDocBody: '正文（支持中/英/日文及代码标识符）',
    fieldDocBodyPlaceholder:
      '粘贴含精确标识符（如 maxClockOffsetMs=250ms）与数值的技术文本，以测试检索与核查...',
    modalCancel: '取消',
    modalSubmit: '构建索引',
    closeLabel: '关闭',
    customBadge: '自定义',
    footerLeft: 'prism-rag · MA ZIYE（九州大学 硕士研究生）',
    footerRight: '确定性前端演示 · Python 评测套件通过 pytest 验证',
  },
  ja: {
    themeToLight: 'ライトモードに切替',
    themeToDark: 'ダークモードに切替',
    githubRepo: 'ソース',
    heroTitle: 'Prism-RAG',
    heroSubtitle:
      'Okapi BM25+ (k1=1.5, b=0.75, δ=0.5)、256次元コサインベクトル、Reciprocal Rank Fusion (RRF) + MMR リランキング、および文単位の引用根拠検証を並列に確認できます。',
    heroMeta: 'Python バックエンド + 決定論的ブラウザ内 TypeScript 実装',
    addCustomDocBtn: '文書を追加',
    methodologyLabel: '手法に関する注記',
    methodologyBody:
      'このページのインデックスはブラウザ内で動き、API キーは不要です。16 件の文書に対して Okapi BM25+ と、ハッシュによる代用ベクトル（ニューラル埋め込みではありません）を使います。上の数値は 2026-12-31 に再測定しました。公開データではキーワード検索だけのほうがハイブリッドより良い順位になります。ベクトル側が代用品にすぎないためです。',
    evidenceLink: 'スクリプトと結果',
    metricScifact: 'SciFact、キーワード NDCG@10',
    metricScifactOthers: 'ハイブリッド 0.574、ベクトル 0.284',
    metricJsquad: 'JSQuAD（日本語）、キーワード NDCG@10',
    metricJsquadOthers: 'ハイブリッド 0.893、ベクトル 0.796',
    metricOwn: '自作 25 件、ハイブリッド NDCG@5',
    metricOwnNote: 'キーワード 0.766。小規模な自作データ',
    metricClaim: '主張の検証、バランス精度',
    metricClaimNote: 'SciFact 209 組。偶然なら 0.50',
    querySectionTitle: 'クエリと融合パラメータ',
    queryInputPlaceholder: 'camelCase 識別子、言い換え、または日本語・中国語のクエリを入力...',
    curatedQueriesLabel: 'プリセット検証クエリ',
    categoryExact: '厳密識別子',
    categoryParaphrase: '言い換え',
    categoryCjk: 'CJK 横断',
    tokenizedOutputLabel: 'コード分割 + CJK バイグラム',
    noTokensMsg: 'クエリを入力すると語幹化・CJK バイグラム結果を表示します。',
    activeConceptsLabel: '一致した概念バケット',
    noConceptsMsg: '事前定義の概念バケットに不一致。ハッシュ投影を使用中。',
    tuningPanelTitle: 'RRF・MMR パラメータ',
    rrfKLabel: 'RRF 定数 k',
    rrfKHint: 'k が小さいと1位の寄与が大きくなり、k=60 は順位のばらつきを平滑化します。',
    mmrLambdaLabel: 'MMR 多様性 λ',
    mmrLambdaHint: 'λ=1.0 は純粋な関連度順。値を下げると重複の多い結果を抑制します。',
    bm25WeightLabel: 'BM25+ 重み',
    denseWeightLabel: 'ベクトル重み',
    proximityRerankLabel: '語彙近接リランキング',
    topKLabel: 'Top-K',
    topKOption: '上位',
    ablationSectionTitle: '検索アブレーション比較',
    ablationSectionSubtitle:
      '疎な語彙一致、オフラインベクトル、および RRF + 近接リランク + MMR の融合結果を並べて比較します。',
    colBm25Title: 'Okapi BM25+',
    colBm25Sub: 'k1=1.5 · b=0.75 · δ=0.5',
    colDenseTitle: 'オフラインベクトル',
    colDenseSub: '256次元 L2正規化 代用モデル',
    colHybridTitle: 'Hybrid RRF + MMR',
    colHybridSub: 'Σ wᵢ/(k + rankᵢ) + 近接',
    hitsLabel: '件',
    expectedBadge: '正解対象',
    noHitsBm25:
      '語彙ヒット 0件。クエリとコーパス間で共通トークンがありません（CJK 横断検索や言い換えにおける疎検索の典型的な弱点）。',
    noHitsGeneric: '一致するチャンクが見つかりませんでした。',
    rrfFormulaHeader: 'RRF',
    sparseRankLabel: 'BM25',
    denseRankLabel: 'Vec',
    unrankedLabel: '圏外',
    newVsLabel: '新規対',
    promotedTitle: '順位上昇',
    rescuedTitle: '圏外から救済:',
    useTopChunksBtn: '上位3件を検証欄へ同期',
    groundingSectionTitle: '主張グラウンディング検証',
    groundingSectionSubtitle:
      '引用付き回答を編集するか、根拠のない主張を追加してください。文単位で未裏付け数値・未知シンボル・極性不一致・不正な [n] 引用を検出します。',
    citedContextHeader: '参照中のソースチャンク ([1] – [3])',
    editableAnswerHeader: '編集可能な引用付き回答',
    injectHallucinationBtn: '根拠のない主張を挿入',
    resetGroundedBtn: '根拠ありテキストに戻す',
    faithfulnessScoreLabel: '忠実度スコア',
    claimsVerifiedLabel: '検証済',
    claimsPartialLabel: '部分支持',
    claimsHallucinatedLabel: '根拠不足',
    verdictVerified: '検証済',
    verdictPartial: '部分支持',
    verdictHallucination: '根拠不足',
    supportScoreLabel: '一致率',
    unsupportedNumbersLabel: '未裏付け数値',
    unsupportedEntitiesLabel: '未裏付け記号',
    invalidCitationsLabel: '無効引用',
    matchedEvidenceLabel: '根拠文',
    corpusDrawerTitle: 'ブラウザ内コーパス',
    docsIndexedCount: '件の文書がメモリにインデックス済',
    inspectAllBtn: 'すべて表示',
    collapseBtn: '折りたたむ',
    modalTitle: 'カスタム文書を追加',
    modalSubtitle: 'ブラウザ上でトークン化し、BM25+ とオフラインベクトル代用インデックスの双方へ追加します。',
    fieldDocTitle: 'タイトル',
    fieldDocTitlePlaceholder: '例: CockroachDB Hybrid Logical Clocks (HLC)',
    fieldBreadcrumb: 'セクションパス',
    fieldBreadcrumbPlaceholder: '例: Distributed Databases > Time > HLC',
    fieldCategory: 'カテゴリ',
    fieldDocBody: '本文（日・英・中・コード識別子対応）',
    fieldDocBodyPlaceholder:
      '識別子（例: maxClockOffsetMs=250ms）や数値を含むテキストを入力して検索と検証を試せます...',
    modalCancel: 'キャンセル',
    modalSubmit: 'インデックス追加',
    closeLabel: '閉じる',
    customBadge: 'カスタム',
    footerLeft: 'prism-rag · MA ZIYE（九州大学 修士課程）',
    footerRight: '決定論的フロントエンドデモ · Python スイートは pytest 検証済',
  },
};
