export interface SuiteNavLink {
  id: 'kv-lab' | 'trace-diff' | 'aegis-flow' | 'prism-rag' | 'sentinel-eval';
  label: string;
  href: string;
  repoUrl: string;
  active?: boolean;
}

export interface ProfileConfig {
  displayName: string;
  githubHandle: string;
  alternateHandle: string;
  affiliation: {
    en: string;
    zh: string;
    ja: string;
  };
  homeUrl: string;
  githubProfileUrl: string;
  repoName: string;
  repoUrl: string;
  liveDemoUrl: string;
  suiteLinks: SuiteNavLink[];
  benchmarkSummary: {
    corpusDocs: number;
    liveDemoDocs: number;
    queryCount: number;
    vectorDim: number;
    rrfK: number;
    mmrLambda: number;
    hybridNdcg5: number;
    hybridMrr: number;
    hybridRecall5: number;
    bm25Ndcg5: number;
    bm25Mrr: number;
    bm25Recall5: number;
    denseNdcg5: number;
    denseMrr: number;
    denseRecall5: number;
    hallucinationF1: number;
    claimCases: number;
  };
}

export const PROFILE_CONFIG: ProfileConfig = {
  displayName: 'MA ZIYE',
  githubHandle: 'MAZIYEkd',
  alternateHandle: 'bbchanchannel',
  affiliation: {
    en: 'M.S. Student @ Kyushu University',
    zh: '九州大学 硕士研究生',
    ja: '九州大学 修士課程',
  },
  homeUrl: 'https://maziyekd.github.io/',
  githubProfileUrl: 'https://github.com/MAZIYEkd',
  repoName: 'prism-rag',
  repoUrl: 'https://github.com/MAZIYEkd/prism-rag',
  liveDemoUrl: 'https://maziyekd.github.io/prism-rag/',
  suiteLinks: [
    {
      id: 'kv-lab',
      label: 'kv-lab',
      href: 'https://maziyekd.github.io/kv-lab/',
      repoUrl: 'https://github.com/MAZIYEkd/kv-lab',
    },
    {
      id: 'trace-diff',
      label: 'trace-diff',
      href: 'https://maziyekd.github.io/trace-diff/',
      repoUrl: 'https://github.com/MAZIYEkd/trace-diff',
    },
    {
      id: 'aegis-flow',
      label: 'aegis-flow',
      href: 'https://maziyekd.github.io/aegis-flow/',
      repoUrl: 'https://github.com/MAZIYEkd/aegis-flow',
    },
    {
      id: 'prism-rag',
      label: 'prism-rag',
      href: 'https://maziyekd.github.io/prism-rag/',
      repoUrl: 'https://github.com/MAZIYEkd/prism-rag',
      active: true,
    },
    {
      id: 'sentinel-eval',
      label: 'sentinel-eval',
      href: 'https://maziyekd.github.io/sentinel-eval/',
      repoUrl: 'https://github.com/MAZIYEkd/sentinel-eval',
    },
  ],
  benchmarkSummary: {
    corpusDocs: 24,
    liveDemoDocs: 16,
    queryCount: 25,
    vectorDim: 256,
    rrfK: 60,
    mmrLambda: 0.9,
    hybridNdcg5: 0.9518,
    hybridMrr: 0.98,
    hybridRecall5: 0.84,
    bm25Ndcg5: 0.7655,
    bm25Mrr: 0.8,
    bm25Recall5: 0.68,
    denseNdcg5: 0.9224,
    denseMrr: 0.9467,
    denseRecall5: 0.84,
    hallucinationF1: 1.0,
    claimCases: 16,
  },
};
