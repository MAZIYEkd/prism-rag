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
  /** Re-tested on 2026-12-31. Source: evidence/prism_rag/results.json in MAZIYEkd/MAZIYEkd.github.io. */
  benchmarkSummary: {
    evidenceUrl: string;
    scifactBm25Ndcg10: number;
    jsquadBm25Ndcg10: number;
    /** On the 25 self-made queries of benchmarks/run_benchmarks.py. */
    ownHybridNdcg5: number;
    claimBalancedAccuracy: number;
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
    evidenceUrl: 'https://github.com/MAZIYEkd/MAZIYEkd.github.io/tree/main/evidence/prism_rag',
    scifactBm25Ndcg10: 0.835,
    jsquadBm25Ndcg10: 0.931,
    ownHybridNdcg5: 0.952,
    claimBalancedAccuracy: 0.62,
  },
};
