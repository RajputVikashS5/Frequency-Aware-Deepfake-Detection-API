import { appConfig } from '../config/appConfig';
import { apiClient } from './api';

const LEGACY_HISTORY_KEY = appConfig.storageKeys.history;
const PAGE_SIZE = 100;
const VERDICT_FILTERS = {
  real: 'LIKELY REAL',
  manipulated: 'LIKELY MANIPULATED',
};

export function mapServerAnalysis(record) {
  const prediction = record.prediction;
  const isInconclusive =
    prediction === 'inconclusive' || record.verdict === 'INCONCLUSIVE';
  const isDiagnostic =
    !prediction || record.verdict === 'DIAGNOSTIC ONLY' || record.verdict === 'NOT APPLICABLE';

  return {
    id: record.id,
    timestamp: record.created_at,
    filename: record.input_filename || 'Untitled image',
    fileSize: Number(record.input_filesize_kb || 0) * 1024,
    verdict: record.verdict,
    isManipulated: prediction === 'likely_manipulated'
      ? true
      : prediction === 'likely_real'
        ? false
        : null,
    isInconclusive,
    isDiagnostic,
    confidencePct: typeof record.score === 'number' ? record.score * 100 : null,
    inferenceAvailable: !isDiagnostic,
    persisted: true,
    metadata: {
      filename: record.input_filename || 'Untitled image',
      fileSize: Number(record.input_filesize_kb || 0) * 1024,
      width: record.input_width,
      height: record.input_height,
      mimeType: record.input_content_type,
    },
    artifacts: Array.isArray(record.artifacts) ? record.artifacts : [],
    visualizations: {},
    findings: [],
    models: [],
    detections: [],
    spectralProfile: [],
  };
}

export const historyService = {
  async getHistory({ cursor = null, filter = 'all' } = {}) {
    const params = { limit: PAGE_SIZE };
    if (cursor) params.cursor = cursor;
    if (VERDICT_FILTERS[filter]) params.verdict = VERDICT_FILTERS[filter];

    const response = await apiClient.get('/api/v1/analyses', { params });
    if (!Array.isArray(response.data?.analyses)) {
      throw new Error('The history API returned an invalid response.');
    }

    return {
      records: response.data.analyses.map(mapServerAnalysis),
      nextCursor: response.data.next_cursor || null,
    };
  },

  async getAnalysisById(id) {
    if (!id) return null;
    const response = await apiClient.get(`/api/v1/analyses/${encodeURIComponent(id)}`);
    if (!response.data || typeof response.data !== 'object') {
      throw new Error('The history API returned an invalid analysis record.');
    }
    return mapServerAnalysis(response.data);
  },

  async getArtifactUrl(analysisId, artifactId) {
    const response = await apiClient.get(
      `/api/v1/analyses/${encodeURIComponent(analysisId)}/artifacts/${encodeURIComponent(artifactId)}/presigned-url`
    );
    if (typeof response.data?.url !== 'string' || !response.data.url) {
      throw new Error('The artifact API did not return a URL.');
    }
    return response.data.url;
  },

  async deleteAnalysis(id) {
    await apiClient.delete(`/api/v1/analyses/${encodeURIComponent(id)}`);
  },

  getLegacyHistory() {
    try {
      const data = localStorage.getItem(LEGACY_HISTORY_KEY);
      if (!data) return [];
      const parsed = JSON.parse(data);
      return Array.isArray(parsed) ? parsed : [];
    } catch (error) {
      console.warn('Could not inspect legacy browser history:', error);
      return [];
    }
  },
};
