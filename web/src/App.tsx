import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Code2,
  Cpu,
  Database,
  ExternalLink,
  Github,
  Layers,
  Plus,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
  X,
  Zap,
} from 'lucide-react';
import { PROFILE_CONFIG } from './config/profile.config';
import {
  CORPUS_DOCUMENTS,
  CURATED_QUERIES,
  CorpusDocument,
  CuratedQuery,
} from './data/corpus';
import {
  ClientHybridRagEngine,
  RankDeltaBadge,
  SourceChunk,
  buildHighlightedSegments,
  synthesizeGroundedAnswerFromHits,
  verifyAtomicClaims,
} from './engine/hybridRagEngine';
import { Language, TRANSLATIONS } from './i18n/translations';

const HighlightedText: React.FC<{ text: string; query: string }> = ({ text, query }) => {
  const segments = useMemo(() => buildHighlightedSegments(text, query), [text, query]);
  return (
    <>
      {segments.map((seg, i) =>
        seg.highlighted ? (
          <mark key={i} className="query-hl">
            {seg.text}
          </mark>
        ) : (
          <React.Fragment key={i}>{seg.text}</React.Fragment>
        )
      )}
    </>
  );
};

const DeltaBadgeView: React.FC<{ badge: RankDeltaBadge; modalityLabel: string }> = ({
  badge,
  modalityLabel,
}) => {
  if (badge.kind === 'up') {
    return (
      <span className="delta-badge up" title={`Promoted +${badge.delta} vs ${modalityLabel}`}>
        ▲ +{badge.delta} {modalityLabel}
      </span>
    );
  }
  if (badge.kind === 'new') {
    return (
      <span className="delta-badge new" title={`Rescued from ${modalityLabel} miss`}>
        ★ NEW vs {modalityLabel}
      </span>
    );
  }
  if (badge.kind === 'down') {
    return (
      <span className="delta-badge down">
        ▼ -{badge.delta} {modalityLabel}
      </span>
    );
  }
  return <span className="delta-badge same">= {modalityLabel}</span>;
};

export const App: React.FC = () => {
  const [lang, setLang] = useState<Language>('en');
  const t = TRANSLATIONS[lang];

  const [documents, setDocuments] = useState<CorpusDocument[]>(CORPUS_DOCUMENTS);
  const [selectedPresetId, setSelectedPresetId] = useState<string>(CURATED_QUERIES[0].id);
  const [query, setQuery] = useState<string>(CURATED_QUERIES[0].query);

  // RRF & MMR Hyperparameters
  const [rrfK, setRrfK] = useState<number>(60);
  const [mmrLambda, setMmrLambda] = useState<number>(0.88);
  const [bm25Weight, setBm25Weight] = useState<number>(1.0);
  const [denseWeight, setDenseWeight] = useState<number>(1.0);
  const [enableProximityRerank, setEnableProximityRerank] = useState<boolean>(true);
  const [topK, setTopK] = useState<number>(5);

  // Atomic Claim Hallucination Inspector state
  const [citedAnswer, setCitedAnswer] = useState<string>(CURATED_QUERIES[0].groundedAnswer);

  // Add Custom Document Modal state
  const [isModalOpen, setIsModalOpen] = useState<boolean>(false);
  const [newDocTitle, setNewDocTitle] = useState<string>('');
  const [newDocBreadcrumb, setNewDocBreadcrumb] = useState<string>('');
  const [newDocCategory, setNewDocCategory] = useState<string>('Distributed Systems');
  const [newDocBody, setNewDocBody] = useState<string>('');

  //Corpus Drawer visibility
  const [showAllCorpus, setShowAllCorpus] = useState<boolean>(false);

  const engine = useMemo(() => new ClientHybridRagEngine(documents), [documents]);

  const activePreset: CuratedQuery | undefined = useMemo(
    () => CURATED_QUERIES.find((q) => q.id === selectedPresetId && q.query === query),
    [selectedPresetId, query]
  );

  const ablation = useMemo(
    () =>
      engine.runAblation(query, {
        rrfK,
        mmrLambda,
        bm25Weight,
        denseWeight,
        enableProximityRerank,
        topK,
      }),
    [engine, query, rrfK, mmrLambda, bm25Weight, denseWeight, enableProximityRerank, topK]
  );

  // Top-3 retrieved hybrid chunks serve as [1], [2], [3] grounding sources
  const groundingSources: SourceChunk[] = useMemo(
    () =>
      ablation.hybridResults.slice(0, 3).map((hit, idx) => ({
        citationId: idx + 1,
        docId: hit.doc.id,
        title: hit.doc.title,
        text: hit.doc.text,
      })),
    [ablation.hybridResults]
  );

  const groundingReport = useMemo(
    () => verifyAtomicClaims(citedAnswer, groundingSources, true),
    [citedAnswer, groundingSources]
  );

  const handleSelectPreset = (preset: CuratedQuery) => {
    setSelectedPresetId(preset.id);
    setQuery(preset.query);
    setCitedAnswer(preset.groundedAnswer);
  };

  const handleInjectHallucination = () => {
    const fakeSentence = activePreset
      ? activePreset.hallucinatedInjection
      : 'Furthermore, this subsystem guarantees 99.94% SRAM compression using 4096-bit Kerberos MD5 leases rotated every 72 hours [9].';

    if (!citedAnswer.includes(fakeSentence)) {
      setCitedAnswer((prev) => `${prev.trim()} ${fakeSentence}`.trim());
    }
  };

  const handleResetGrounded = () => {
    if (activePreset) {
      setCitedAnswer(activePreset.groundedAnswer);
    } else {
      setCitedAnswer(synthesizeGroundedAnswerFromHits(ablation.hybridResults));
    }
  };

  const handleSyncFromTopChunks = () => {
    const generated = synthesizeGroundedAnswerFromHits(ablation.hybridResults);
    if (generated) {
      setCitedAnswer(generated);
    }
  };

  const handleAddCustomDocument = (e: React.FormEvent) => {
    e.preventDefault();
    const title = newDocTitle.trim();
    const text = newDocBody.trim();
    if (!title || !text) return;

    const customIndex = documents.filter((d) => d.isCustom).length + 1;
    const customDoc: CorpusDocument = {
      id: `doc-custom-${String(customIndex).padStart(2, '0')}`,
      title,
      breadcrumb: newDocBreadcrumb.trim() || `Custom Knowledge > ${newDocCategory}`,
      category: newDocCategory,
      text,
      isCustom: true,
    };

    const nextDocs = [customDoc, ...documents];
    setDocuments(nextDocs);
    setQuery(title);
    setSelectedPresetId('');
    const firstSentences = text
      .split(/(?<=[.!?。！？])\s+/)
      .filter(Boolean)
      .slice(0, 2)
      .map((s) => `${s.replace(/[.。!?]+$/, '')} [1].`)
      .join(' ');
    if (firstSentences) {
      setCitedAnswer(firstSentences);
    }

    setNewDocTitle('');
    setNewDocBreadcrumb('');
    setNewDocBody('');
    setIsModalOpen(false);
  };

  const faithfulnessPct = Math.round(groundingReport.faithfulnessScore * 1000) / 10;
  const meterTier =
    groundingReport.faithfulnessScore >= 0.8
      ? 'high'
      : groundingReport.faithfulnessScore >= 0.45
        ? 'medium'
        : 'low';
  const meterColor =
    meterTier === 'high' ? '#10b981' : meterTier === 'medium' ? '#f59e0b' : '#f43f5e';

  const bench = PROFILE_CONFIG.benchmarkSummary;

  return (
    <div>
      {/* Unified Cross-Suite Header Bar */}
      <header className="suite-topbar">
        <div className="suite-topbar-inner">
          <div className="suite-author-group">
            <a
              href={PROFILE_CONFIG.githubProfileUrl}
              target="_blank"
              rel="noreferrer"
              className="author-badge"
              title={`${PROFILE_CONFIG.authorName} (${PROFILE_CONFIG.githubHandle} / ${PROFILE_CONFIG.aliasHandle})`}
            >
              <span>{PROFILE_CONFIG.authorName}</span>
              <span style={{ opacity: 0.75 }}>{PROFILE_CONFIG.githubHandle}</span>
            </a>
            <span className="author-affiliation">{PROFILE_CONFIG.affiliation[lang]}</span>
          </div>

          <nav className="suite-nav-links" aria-label="Cross-Suite Navigation">
            {PROFILE_CONFIG.suiteLinks.map((link) => (
              <a
                key={link.id}
                href={link.href}
                className={`suite-nav-pill ${link.active ? 'active' : ''}`}
              >
                <span>{link.label[lang]}</span>
              </a>
            ))}
          </nav>

          <div className="suite-right-controls">
            <div className="lang-switcher" role="group" aria-label="Language Switcher">
              {(['en', 'zh', 'ja'] as const).map((code) => (
                <button
                  key={code}
                  type="button"
                  className={`lang-btn ${lang === code ? 'active' : ''}`}
                  onClick={() => setLang(code)}
                >
                  {code === 'en' ? 'EN' : code === 'zh' ? '中文' : '日本語'}
                </button>
              ))}
            </div>
            <a
              href={PROFILE_CONFIG.repoUrl}
              target="_blank"
              rel="noreferrer"
              className="repo-link-btn"
            >
              <Github size={14} />
              <span>{t.githubRepo}</span>
              <ExternalLink size={12} />
            </a>
          </div>
        </div>
      </header>

      <main className="workbench-shell">
        {/* Hero + Verified Benchmark Strip */}
        <section className="hero-card">
          <div className="hero-top-row">
            <div>
              <div className="hero-eyebrow">
                <Sparkles size={12} />
                <span>{t.heroBadge}</span>
              </div>
              <h1 className="hero-title">{t.heroTitle}</h1>
              <p className="hero-subtitle">{t.heroSubtitle}</p>
            </div>
            <button
              type="button"
              className="primary-action-btn"
              onClick={() => setIsModalOpen(true)}
            >
              <Plus size={16} />
              <span>{t.addCustomDocBtn}</span>
            </button>
          </div>

          <div className="benchmark-strip">
            <div className="bench-stat">
              <span className="bench-stat-label">{t.metricHybridNdcg}</span>
              <div className="bench-stat-value-row">
                <span className="bench-stat-value">{bench.hybridNdcg5.toFixed(4)}</span>
                <span className="bench-stat-delta">+24.3% {t.metricVsBm25}</span>
              </div>
            </div>
            <div className="bench-stat">
              <span className="bench-stat-label">{t.metricMrr}</span>
              <div className="bench-stat-value-row">
                <span className="bench-stat-value">{bench.hybridMrr.toFixed(4)}</span>
                <span className="bench-stat-delta">+3.2% {t.metricVsDense}</span>
              </div>
            </div>
            <div className="bench-stat">
              <span className="bench-stat-label">Recall@5 ({bench.corpusDocs} Docs / {bench.queryCount} Qs)</span>
              <div className="bench-stat-value-row">
                <span className="bench-stat-value">{(bench.hybridRecall5 * 100).toFixed(1)}%</span>
                <span className="bench-stat-delta">+16.0 pts vs BM25+</span>
              </div>
            </div>
            <div className="bench-stat">
              <span className="bench-stat-label">{t.metricClaimF1}</span>
              <div className="bench-stat-value-row">
                <span className="bench-stat-value">{bench.hallucinationF1.toFixed(2)}</span>
                <span className="bench-stat-delta">16/16 Atomic Claims</span>
              </div>
            </div>
          </div>
        </section>

        {/* Section 1: Multilingual & Code-Aware Query Explorer + RRF/MMR Controls */}
        <section className="panel-card">
          <div className="section-header-row">
            <div>
              <h2 className="section-title">
                <Code2 size={18} color="#38bdf8" />
                <span>{t.querySectionTitle}</span>
              </h2>
            </div>
          </div>

          <div className="query-layout-grid">
            <div className="query-left-col">
              <div className="search-input-box">
                <Search size={17} className="search-icon" />
                <input
                  type="text"
                  className="search-input"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder={t.queryInputPlaceholder}
                  aria-label="Hybrid IR Search Query"
                />
                <span className="latency-pill">{ablation.latencyMs.toFixed(2)} ms</span>
              </div>

              <div className="presets-label">{t.curatedQueriesLabel}</div>
              <div className="preset-chips-grid">
                {CURATED_QUERIES.map((preset) => {
                  const isActive = preset.query === query;
                  const catLabel =
                    preset.category === 'exact_identifier'
                      ? t.categoryExact
                      : preset.category === 'conceptual_paraphrase'
                        ? t.categoryParaphrase
                        : t.categoryCjk;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      className={`preset-chip ${isActive ? 'active' : ''}`}
                      onClick={() => handleSelectPreset(preset)}
                    >
                      <span className={`archetype-tag ${preset.category}`}>
                        {preset.id} · {catLabel}
                      </span>
                      <span>{preset.label[lang]}</span>
                    </button>
                  );
                })}
              </div>

              {/* Tokenizer + Dense Semantic Subspace Inspector */}
              <div className="diagnostic-strip">
                <div className="diag-row">
                  <span className="diag-label">{t.tokenizedOutputLabel}:</span>
                  {ablation.queryTokens.length > 0 ? (
                    ablation.queryTokens.slice(0, 22).map((tok, idx) => (
                      <span key={`${tok}-${idx}`} className="token-badge">
                        {tok}
                      </span>
                    ))
                  ) : (
                    <span className="slider-hint">{t.noTokensMsg}</span>
                  )}
                </div>
                <div className="diag-row">
                  <span className="diag-label">{t.activeConceptsLabel}:</span>
                  {ablation.activatedConcepts.length > 0 ? (
                    ablation.activatedConcepts.map((cid) => (
                      <span key={cid} className="concept-badge">
                        {cid}
                      </span>
                    ))
                  ) : (
                    <span className="slider-hint">{t.noConceptsMsg}</span>
                  )}
                </div>
              </div>
            </div>

            {/* Right Column: Live Hyperparameter Sliders */}
            <div className="tuning-box">
              <div className="tuning-box-header">
                <Sliders size={15} color="#38bdf8" />
                <span>{t.tuningPanelTitle}</span>
              </div>

              <div className="slider-control">
                <div className="slider-label-row">
                  <span>{t.rrfKLabel}</span>
                  <span className="slider-val">k = {rrfK}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={100}
                  step={1}
                  value={rrfK}
                  onChange={(e) => setRrfK(Number(e.target.value))}
                  className="range-input"
                />
                <span className="slider-hint">{t.rrfKHint}</span>
              </div>

              <div className="slider-control">
                <div className="slider-label-row">
                  <span>{t.mmrLambdaLabel}</span>
                  <span className="slider-val">λ = {mmrLambda.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={1.0}
                  step={0.02}
                  value={mmrLambda}
                  onChange={(e) => setMmrLambda(Number(e.target.value))}
                  className="range-input"
                />
                <span className="slider-hint">{t.mmrLambdaHint}</span>
              </div>

              <div className="weights-two-col">
                <div className="slider-control">
                  <div className="slider-label-row">
                    <span>{t.bm25WeightLabel}</span>
                    <span className="slider-val">{bm25Weight.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={3}
                    step={0.1}
                    value={bm25Weight}
                    onChange={(e) => setBm25Weight(Number(e.target.value))}
                    className="range-input"
                  />
                </div>
                <div className="slider-control">
                  <div className="slider-label-row">
                    <span>{t.denseWeightLabel}</span>
                    <span className="slider-val">{denseWeight.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={3}
                    step={0.1}
                    value={denseWeight}
                    onChange={(e) => setDenseWeight(Number(e.target.value))}
                    className="range-input"
                  />
                </div>
              </div>

              <div className="tuning-footer-row">
                <label className="checkbox-label">
                  <input
                    type="checkbox"
                    checked={enableProximityRerank}
                    onChange={(e) => setEnableProximityRerank(e.target.checked)}
                  />
                  <span>{t.proximityRerankLabel}</span>
                </label>

                <label className="checkbox-label">
                  <span>{t.topKLabel}:</span>
                  <select
                    className="topk-select"
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                  >
                    <option value={3}>Top 3</option>
                    <option value={5}>Top 5</option>
                    <option value={8}>Top 8</option>
                  </select>
                </label>
              </div>
            </div>
          </div>
        </section>

        {/* Section 2: Live 3-Column Ablation Comparator */}
        <section className="panel-card">
          <div className="section-header-row">
            <div>
              <h2 className="section-title">
                <Layers size={18} color="#818cf8" />
                <span>{t.ablationSectionTitle}</span>
              </h2>
              <p className="section-subtitle">{t.ablationSectionSubtitle}</p>
            </div>
            <button
              type="button"
              className="secondary-btn"
              onClick={handleSyncFromTopChunks}
            >
              <Zap size={14} color="#38bdf8" />
              <span>{t.useTopChunksBtn}</span>
            </button>
          </div>

          <div className="ablation-three-col">
            {/* Column 1: Sparse Okapi BM25+ */}
            <div className="modality-column">
              <div className="col-header">
                <div>
                  <div className="col-title">
                    <Database size={15} color="#38bdf8" />
                    <span>{t.colBm25Title}</span>
                  </div>
                  <div className="col-formula-sub">{t.colBm25Sub}</div>
                </div>
                <span className="score-mono">{ablation.bm25Results.length} hits</span>
              </div>

              {ablation.bm25Results.length === 0 ? (
                <div className="empty-modality-box">{t.noHitsBm25}</div>
              ) : (
                ablation.bm25Results.map((item) => {
                  const isGold = activePreset?.expectedPrimaryDocId === item.doc.id;
                  return (
                    <article
                      key={item.doc.id}
                      className={`hit-card ${isGold ? 'gold-target' : ''}`}
                    >
                      <div className="hit-top-bar">
                        <span className="rank-circle">#{item.rank}</span>
                        <span className="score-mono">BM25+ = {item.score.toFixed(3)}</span>
                      </div>
                      <h3 className="hit-title">
                        <HighlightedText text={item.doc.title} query={query} />
                      </h3>
                      <div className="hit-breadcrumb">{item.doc.breadcrumb}</div>
                      <p className="hit-snippet">
                        <HighlightedText text={item.doc.text} query={query} />
                      </p>
                      {item.matchedTerms.length > 0 && (
                        <div className="explain-pills">
                          {item.matchedTerms.slice(0, 5).map((term) => (
                            <span key={term} className="term-pill">
                              {term} +{item.termContributions[term]?.toFixed(2)}
                            </span>
                          ))}
                        </div>
                      )}
                    </article>
                  );
                })
              )}
            </div>

            {/* Column 2: Dense Vector Cosine */}
            <div className="modality-column">
              <div className="col-header">
                <div>
                  <div className="col-title">
                    <Cpu size={15} color="#a78bfa" />
                    <span>{t.colDenseTitle}</span>
                  </div>
                  <div className="col-formula-sub">{t.colDenseSub}</div>
                </div>
                <span className="score-mono">{ablation.denseResults.length} hits</span>
              </div>

              {ablation.denseResults.length === 0 ? (
                <div className="empty-modality-box">{t.noHitsGeneric}</div>
              ) : (
                ablation.denseResults.map((item) => {
                  const isGold = activePreset?.expectedPrimaryDocId === item.doc.id;
                  return (
                    <article
                      key={item.doc.id}
                      className={`hit-card ${isGold ? 'gold-target' : ''}`}
                    >
                      <div className="hit-top-bar">
                        <span className="rank-circle">#{item.rank}</span>
                        <span className="score-mono">cos(θ) = {item.score.toFixed(4)}</span>
                      </div>
                      <h3 className="hit-title">
                        <HighlightedText text={item.doc.title} query={query} />
                      </h3>
                      <div className="hit-breadcrumb">{item.doc.breadcrumb}</div>
                      <p className="hit-snippet">
                        <HighlightedText text={item.doc.text} query={query} />
                      </p>
                      {item.matchedConcepts.length > 0 && (
                        <div className="explain-pills">
                          {item.matchedConcepts.map((cid) => (
                            <span key={cid} className="concept-pill">
                              {cid}
                            </span>
                          ))}
                        </div>
                      )}
                    </article>
                  );
                })
              )}
            </div>

            {/* Column 3: Prism Hybrid RRF + MMR */}
            <div className="modality-column hybrid-highlight">
              <div className="col-header">
                <div>
                  <div className="col-title">
                    <Sparkles size={15} color="#10b981" />
                    <span>{t.colHybridTitle}</span>
                  </div>
                  <div className="col-formula-sub">{t.colHybridSub}</div>
                </div>
                <span className="score-mono">k={rrfK} · λ={mmrLambda.toFixed(2)}</span>
              </div>

              {ablation.hybridResults.length === 0 ? (
                <div className="empty-modality-box">{t.noHitsGeneric}</div>
              ) : (
                ablation.hybridResults.map((item) => {
                  const isGold = activePreset?.expectedPrimaryDocId === item.doc.id;
                  return (
                    <article
                      key={item.doc.id}
                      className={`hit-card ${isGold ? 'gold-target' : ''}`}
                    >
                      <div className="hit-top-bar">
                        <div className="delta-badges-row">
                          <span className="rank-circle">
                            #{item.rank} {item.rank <= 3 ? `[${item.rank}]` : ''}
                          </span>
                          <DeltaBadgeView badge={item.deltaVsBm25} modalityLabel="BM25" />
                          <DeltaBadgeView badge={item.deltaVsDense} modalityLabel="Dense" />
                        </div>
                        <span className="score-mono">RRF = {item.finalScore.toFixed(4)}</span>
                      </div>

                      <h3 className="hit-title">
                        <HighlightedText text={item.doc.title} query={query} />
                      </h3>
                      <div className="hit-breadcrumb">{item.doc.breadcrumb}</div>

                      <div className="rrf-math-box">
                        <div>
                          {t.rrfFormulaHeader}: {item.rrfFormulaText}
                        </div>
                        <div className="rrf-provenance-row">
                          <span>
                            {t.sparseRankLabel}:{' '}
                            {item.bm25Rank !== null ? `#${item.bm25Rank}` : t.unrankedLabel}
                          </span>
                          <span>
                            {t.denseRankLabel}:{' '}
                            {item.denseRank !== null ? `#${item.denseRank}` : t.unrankedLabel}
                          </span>
                          {item.mmrPenalty > 0 && <span>MMR Δ: -{item.mmrPenalty.toFixed(4)}</span>}
                        </div>
                      </div>

                      <p className="hit-snippet">
                        <HighlightedText text={item.doc.text} query={query} />
                      </p>

                      {(item.matchedTerms.length > 0 || item.matchedConcepts.length > 0) && (
                        <div className="explain-pills">
                          {item.matchedTerms.slice(0, 3).map((term) => (
                            <span key={term} className="term-pill">
                              {term}
                            </span>
                          ))}
                          {item.matchedConcepts.slice(0, 2).map((cid) => (
                            <span key={cid} className="concept-pill">
                              {cid}
                            </span>
                          ))}
                        </div>
                      )}
                    </article>
                  );
                })
              )}
            </div>
          </div>
        </section>

        {/* Section 3: Interactive Atomic Claim Hallucination Inspector */}
        <section className="panel-card">
          <div className="section-header-row">
            <div>
              <h2 className="section-title">
                <ShieldCheck size={18} color="#10b981" />
                <span>{t.groundingSectionTitle}</span>
              </h2>
              <p className="section-subtitle">{t.groundingSectionSubtitle}</p>
            </div>
          </div>

          <div className="grounding-grid">
            {/* Left Column: Active [1]-[3] Cited Chunks + Editable Answer Box */}
            <div className="grounding-left-col">
              <div className="sub-header">
                <span>{t.editableAnswerHeader}</span>
              </div>

              <textarea
                className="answer-editor-textarea"
                value={citedAnswer}
                onChange={(e) => setCitedAnswer(e.target.value)}
                aria-label="Editable Cited RAG Response"
              />

              <div className="editor-actions-row">
                <button
                  type="button"
                  className="danger-inject-btn"
                  onClick={handleInjectHallucination}
                >
                  <ShieldAlert size={15} />
                  <span>{t.injectHallucinationBtn}</span>
                </button>

                <button
                  type="button"
                  className="secondary-btn"
                  onClick={handleResetGrounded}
                >
                  <RotateCcw size={14} />
                  <span>{t.resetGroundedBtn}</span>
                </button>
              </div>

              <div className="sub-header" style={{ marginTop: 6 }}>
                <span>{t.citedContextHeader}</span>
              </div>

              <div className="context-chunks-stack">
                {groundingSources.map((src) => (
                  <div key={src.citationId} className="source-chunk-card">
                    <div className="source-chunk-header">
                      <span className="citation-tag">[{src.citationId}]</span>
                      <span>{src.title}</span>
                    </div>
                    <p className="source-chunk-body">{src.text}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Right Column: Live Faithfulness Meter + Sentence-Level Claim Grading */}
            <div className="grounding-right-col">
              <div className="faithfulness-meter-card">
                <div className="meter-top-row">
                  <div>
                    <div className="bench-stat-label">{t.faithfulnessScoreLabel}</div>
                    <div className={`faithfulness-big-score ${meterTier}`}>
                      {faithfulnessPct.toFixed(1)}%{' '}
                      <span style={{ fontSize: 13, fontWeight: 500, opacity: 0.8 }}>
                        ({groundingReport.faithfulnessScore.toFixed(4)})
                      </span>
                    </div>
                  </div>

                  <div className="meter-counts-row">
                    <span className="count-dot" style={{ color: '#10b981' }}>
                      <CheckCircle2 size={14} />
                      {t.claimsVerifiedLabel}: {groundingReport.verifiedClaims}
                    </span>
                    <span className="count-dot" style={{ color: '#f59e0b' }}>
                      <AlertTriangle size={14} />
                      {t.claimsPartialLabel}: {groundingReport.partiallySupportedClaims}
                    </span>
                    <span className="count-dot" style={{ color: '#f43f5e' }}>
                      <ShieldAlert size={14} />
                      {t.claimsHallucinatedLabel}: {groundingReport.hallucinatedClaims}
                    </span>
                  </div>
                </div>

                <div className="meter-bar-track">
                  <div
                    className="meter-bar-fill"
                    style={{
                      width: `${Math.max(3, faithfulnessPct)}%`,
                      backgroundColor: meterColor,
                    }}
                  />
                </div>
              </div>

              <div className="claims-list">
                {groundingReport.claims.map((claim) => {
                  const verdictLabel =
                    claim.verdict === 'VERIFIED'
                      ? `${t.verdictVerified} ${claim.citations.map((c) => `[${c}]`).join('')}`
                      : claim.verdict === 'PARTIALLY_SUPPORTED'
                        ? t.verdictPartial
                        : t.verdictHallucination;

                  return (
                    <div key={claim.claimIndex} className={`claim-card ${claim.verdict}`}>
                      <div className="claim-header-row">
                        <span className={`verdict-pill ${claim.verdict}`}>
                          {claim.verdict === 'VERIFIED' ? (
                            <CheckCircle2 size={13} />
                          ) : claim.verdict === 'PARTIALLY_SUPPORTED' ? (
                            <AlertTriangle size={13} />
                          ) : (
                            <ShieldAlert size={13} />
                          )}
                          <span>
                            #{claim.claimIndex} · {verdictLabel}
                          </span>
                        </span>
                        <span className="score-mono">
                          {t.supportScoreLabel}: {(claim.supportScore * 100).toFixed(1)}%
                        </span>
                      </div>

                      <p className="claim-sentence">{claim.claimText}</p>

                      {(claim.unsupportedNumbers.length > 0 ||
                        claim.unsupportedEntities.length > 0 ||
                        claim.invalidCitations.length > 0) && (
                        <div className="violation-tags-row">
                          {claim.unsupportedNumbers.map((num) => (
                            <span key={`num-${num}`} className="violation-chip">
                              {t.unsupportedNumbersLabel}: {num}
                            </span>
                          ))}
                          {claim.unsupportedEntities.map((ent) => (
                            <span key={`ent-${ent}`} className="violation-chip">
                              {t.unsupportedEntitiesLabel}: {ent}
                            </span>
                          ))}
                          {claim.invalidCitations.map((cid) => (
                            <span key={`cid-${cid}`} className="violation-chip">
                              {t.invalidCitationsLabel}: [{cid}]
                            </span>
                          ))}
                        </div>
                      )}

                      <div className="claim-reason">{claim.reason}</div>

                      {claim.matchedEvidence && (
                        <p className="evidence-quote">
                          <strong>{t.matchedEvidenceLabel}:</strong> {claim.matchedEvidence}
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </section>

        {/* Indexed Corpus Overview Drawer */}
        <section className="panel-card">
          <div className="section-header-row">
            <div>
              <h2 className="section-title">
                <BookOpen size={18} color="#38bdf8" />
                <span>{t.corpusDrawerTitle}</span>
              </h2>
              <p className="section-subtitle">
                {documents.length} {t.docsIndexedCount}
              </p>
            </div>
            <button
              type="button"
              className="secondary-btn"
              onClick={() => setShowAllCorpus((prev) => !prev)}
            >
              <span>{showAllCorpus ? 'Collapse' : `Inspect All (${documents.length})`}</span>
            </button>
          </div>

          <div className="corpus-grid">
            {(showAllCorpus ? documents : documents.slice(0, 8)).map((doc) => (
              <div key={doc.id} className="corpus-mini-card">
                <div className="corpus-mini-top">
                  <span className="corpus-doc-id">{doc.id}</span>
                  <div style={{ display: 'flex', gap: 5 }}>
                    {doc.isCustom && <span className="custom-pill">{t.customBadge}</span>}
                    <span className="corpus-cat-tag">{doc.category}</span>
                  </div>
                </div>
                <strong style={{ fontSize: 12.5, color: '#f1f5f9' }}>{doc.title}</strong>
                <span className="hit-breadcrumb">{doc.breadcrumb}</span>
              </div>
            ))}
          </div>
        </section>

        <footer className="workbench-footer">{t.footerNote}</footer>
      </main>

      {/* Add Custom Document Modal */}
      {isModalOpen && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          onClick={() => setIsModalOpen(false)}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="section-header-row">
              <div>
                <h2 className="section-title">{t.modalTitle}</h2>
                <p className="section-subtitle">{t.modalSubtitle}</p>
              </div>
              <button
                type="button"
                className="secondary-btn"
                onClick={() => setIsModalOpen(false)}
                aria-label="Close modal"
              >
                <X size={15} />
              </button>
            </div>

            <form
              onSubmit={handleAddCustomDocument}
              style={{ display: 'flex', flexDirection: 'column', gap: 14 }}
            >
              <div className="form-field">
                <label htmlFor="doc-title-input">{t.fieldDocTitle}</label>
                <input
                  id="doc-title-input"
                  type="text"
                  required
                  className="form-input"
                  value={newDocTitle}
                  onChange={(e) => setNewDocTitle(e.target.value)}
                  placeholder={t.fieldDocTitlePlaceholder}
                />
              </div>

              <div className="weights-two-col">
                <div className="form-field">
                  <label htmlFor="doc-breadcrumb-input">{t.fieldBreadcrumb}</label>
                  <input
                    id="doc-breadcrumb-input"
                    type="text"
                    className="form-input"
                    value={newDocBreadcrumb}
                    onChange={(e) => setNewDocBreadcrumb(e.target.value)}
                    placeholder={t.fieldBreadcrumbPlaceholder}
                  />
                </div>
                <div className="form-field">
                  <label htmlFor="doc-category-input">{t.fieldCategory}</label>
                  <select
                    id="doc-category-input"
                    className="form-input"
                    value={newDocCategory}
                    onChange={(e) => setNewDocCategory(e.target.value)}
                  >
                    <option value="Distributed Systems">Distributed Systems</option>
                    <option value="AI Systems">AI Systems</option>
                    <option value="Databases">Databases</option>
                    <option value="IR & Vector Search">IR & Vector Search</option>
                    <option value="Networking">Networking</option>
                    <option value="Security">Security</option>
                    <option value="Infrastructure">Infrastructure</option>
                  </select>
                </div>
              </div>

              <div className="form-field">
                <label htmlFor="doc-body-input">{t.fieldDocBody}</label>
                <textarea
                  id="doc-body-input"
                  required
                  className="form-textarea"
                  value={newDocBody}
                  onChange={(e) => setNewDocBody(e.target.value)}
                  placeholder={t.fieldDocBodyPlaceholder}
                />
              </div>

              <div className="modal-actions">
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() => setIsModalOpen(false)}
                >
                  {t.modalCancel}
                </button>
                <button type="submit" className="primary-action-btn">
                  <Plus size={15} />
                  <span>{t.modalSubmit}</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};

export default App;
