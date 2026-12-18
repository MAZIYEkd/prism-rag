export interface SuiteNavLink {
  id: 'hub' | 'aegis-flow' | 'prism-rag' | 'sentinel-eval';
  label: {
    en: string;
    zh: string;
    ja: string;
  };
  shortLabel: string;
  href: string;
  active?: boolean;
}

export interface ProfileConfig {
  authorName: string;
  githubHandle: string;
  aliasHandle: string;
  affiliation: {
    en: string;
    zh: string;
    ja: string;
  };
  githubProfileUrl: string;
  repoUrl: string;
  liveDemoUrl: string;
  suiteLinks: SuiteNavLink[];
  benchmarkSummary: {
    corpusDocs: number;
    queryCount: number;
    vectorDim: number;
    rrfK: number;
    mmrLambda: number;
    hybridNdcg5: number;
    hybridMrr: number;
    hybridRecall5: number;
    bm25Ndcg5: number;
    denseNdcg5: number;
    hallucinationF1: number;
  };
}

export const PROFILE_CONFIG: ProfileConfig = {
  authorName: 'MA ZIYE',
  githubHandle: '@MAZIYEkd',
  aliasHandle: 'bbchanchannel',
  affiliation: {
    en: 'M.S. @ Kyushu University',
    zh: '九州大学 硕士 (M.S.)',
    ja: '九州大学大学院 修士課程',
  },
  githubProfileUrl: 'https://github.com/MAZIYEkd',
  repoUrl: 'https://github.com/MAZIYEkd/prism-rag',
  liveDemoUrl: 'https://maziyekd.github.io/prism-rag/',
  suiteLinks: [
    {
      id: 'hub',
      shortLabel: 'Portfolio Hub',
      label: {
        en: '← Portfolio Hub',
        zh: '← 作品集主页',
        ja: '← ポートフォリオ',
      },
      href: 'https://maziyekd.github.io/',
    },
    {
      id: 'aegis-flow',
      shortLabel: 'Aegis-Flow',
      label: {
        en: 'Aegis-Flow Studio',
        zh: 'Aegis-Flow 编排台',
        ja: 'Aegis-Flow Studio',
      },
      href: 'https://maziyekd.github.io/aegis-flow/',
    },
    {
      id: 'prism-rag',
      shortLabel: 'Prism-RAG',
      label: {
        en: 'Prism-RAG Workbench',
        zh: 'Prism-RAG 检索工作台',
        ja: 'Prism-RAG Workbench',
      },
      href: 'https://maziyekd.github.io/prism-rag/',
      active: true,
    },
    {
      id: 'sentinel-eval',
      shortLabel: 'Sentinel-Eval',
      label: {
        en: 'Sentinel-Eval Console',
        zh: 'Sentinel-Eval 评测台',
        ja: 'Sentinel-Eval Console',
      },
      href: 'https://maziyekd.github.io/sentinel-eval/',
    },
  ],
  benchmarkSummary: {
    corpusDocs: 24,
    queryCount: 25,
    vectorDim: 256,
    rrfK: 60,
    mmrLambda: 0.9,
    hybridNdcg5: 0.9518,
    hybridMrr: 0.98,
    hybridRecall5: 0.84,
    bm25Ndcg5: 0.7655,
    denseNdcg5: 0.9224,
    hallucinationF1: 1.0,
  },
};
