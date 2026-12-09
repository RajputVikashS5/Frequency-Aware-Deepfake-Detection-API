import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import AnalyzePage from './AnalyzePage';
import HistoryPage from './HistoryPage';
import ResultsPage from './ResultsPage';
import { apiClient } from '../services/api';
import { appConfig } from '../config/appConfig';
import { authService } from '../services/authService';

const analysisId = 'analysis-e2e-1';
const artifactId = 'artifact-e2e-1';
const artifactUrl = 'https://storage.example.test/signed-image';

function makeRecord() {
  return {
    id: analysisId,
    created_at: '2025-01-02T03:04:05',
    input_filename: 'sample.jpg',
    input_filesize_kb: 1,
    input_width: 512,
    input_height: 512,
    input_content_type: 'image/jpeg',
    prediction: 'likely_manipulated',
    score: 0.87,
    real_probability: 0.13,
    fake_probability: 0.87,
    verdict: 'LIKELY MANIPULATED',
    status: 'completed',
    artifacts: [
      {
        id: artifactId,
        artifact_type: 'uploaded_image',
        content_type: 'image/jpeg',
        width: 512,
        height: 512,
        filesize_bytes: 1024,
      },
    ],
  };
}

function TestRoutes() {
  return (
    <Routes>
      <Route path="/analyze" element={<AnalyzePage />} />
      <Route path="/history" element={<HistoryPage />} />
      <Route path="/results/:analysisId" element={<ResultsPage />} />
    </Routes>
  );
}

describe('server-backed history flow', () => {
  let originalAdapter;
  let originalDemoMode;
  let originalCreateObjectURL;
  let originalRevokeObjectURL;
  let record;
  let requests;

  beforeEach(() => {
    vi.clearAllMocks();
    originalAdapter = apiClient.defaults.adapter;
    originalDemoMode = appConfig.isDemoMode;
    originalCreateObjectURL = URL.createObjectURL;
    originalRevokeObjectURL = URL.revokeObjectURL;
    appConfig.isDemoMode = false;
    sessionStorage.setItem(appConfig.storageKeys.authToken, 'verified-test-token');
    localStorage.setItem(
      appConfig.storageKeys.history,
      JSON.stringify([{ id: 'legacy-local-1', filename: 'old-local.jpg' }])
    );
    record = null;
    requests = [];

    Object.defineProperty(URL, 'createObjectURL', {
      configurable: true,
      value: vi.fn(() => 'blob:upload-preview'),
    });
    Object.defineProperty(URL, 'revokeObjectURL', {
      configurable: true,
      value: vi.fn(),
    });
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ status: 'ok' }),
    }));

    apiClient.defaults.adapter = async (config) => {
      requests.push(config);
      const method = config.method.toLowerCase();
      const path = config.url;
      let data;

      if (method === 'post' && path === '/api/v1/analyze') {
        record = makeRecord();
        data = {
          id: analysisId,
          persisted: true,
          status: 'inference_complete',
          inference_available: true,
          prediction: 'likely_manipulated',
          score: 0.87,
          real_probability: 0.13,
          fake_probability: 0.87,
          checkpoint_task: 'faceforensicspp',
          score_type: 'model probability',
          model_version: 'rgb:test-model',
          verdict_state: 'LIKELY MANIPULATED',
          metadata: {
            filename: 'sample.jpg',
            filesize_kb: 1,
            dimensions: '512x512',
            sha256: 'abc123',
          },
          visualizations: {},
          spectral_profile: [],
          findings: [],
          models: [],
          detections: [],
        };
      } else if (method === 'get' && path === '/api/v1/analyses') {
        data = {
          analyses: record ? [record] : [],
          next_cursor: null,
        };
      } else if (method === 'get' && path === `/api/v1/analyses/${analysisId}`) {
        if (!record) throw new Error('Analysis not found');
        data = record;
      } else if (
        method === 'get' &&
        path === `/api/v1/analyses/${analysisId}/artifacts/${artifactId}/presigned-url`
      ) {
        if (!record) throw new Error('Artifact not found');
        data = { url: artifactUrl, expires_in: 300 };
      } else if (method === 'delete' && path === `/api/v1/analyses/${analysisId}`) {
        record = null;
        data = { deleted: true };
      } else {
        throw new Error(`Unexpected API request: ${method} ${path}`);
      }

      return {
        data,
        status: 200,
        statusText: 'OK',
        headers: {},
        config,
        request: {},
      };
    };
  });

  afterEach(() => {
    apiClient.defaults.adapter = originalAdapter;
    appConfig.isDemoMode = originalDemoMode;
    authService.logout();
    localStorage.removeItem(appConfig.storageKeys.history);
    vi.unstubAllGlobals();
    if (originalCreateObjectURL) {
      Object.defineProperty(URL, 'createObjectURL', {
        configurable: true,
        value: originalCreateObjectURL,
      });
    } else {
      delete URL.createObjectURL;
    }
    if (originalRevokeObjectURL) {
      Object.defineProperty(URL, 'revokeObjectURL', {
        configurable: true,
        value: originalRevokeObjectURL,
      });
    } else {
      delete URL.revokeObjectURL;
    }
  });

  it('uploads a persisted analysis, opens its retained artifact, and deletes server history', async () => {
    render(
      <MemoryRouter initialEntries={['/analyze']}>
        <TestRoutes />
      </MemoryRouter>
    );

    const file = new File(['image-bytes'], 'sample.jpg', { type: 'image/jpeg' });
    fireEvent.change(document.querySelector('input[type="file"]'), {
      target: { files: [file] },
    });
    expect(await screen.findByRole('heading', { name: 'sample.jpg' })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /analyze image/i }));
    expect(await screen.findByText('Saved to your account history.')).toBeInTheDocument();
    expect(record?.id).toBe(analysisId);

    const navigation = screen.getByRole('navigation', { name: /main navigation/i });
    fireEvent.click(within(navigation).getByRole('link', { name: 'History' }));
    expect(await screen.findByText('sample.jpg')).toBeInTheDocument();
    expect(screen.getByText(/1 local record remains/i)).toBeInTheDocument();

    fireEvent.click(within(document.querySelector('tbody')).getByRole('link', { name: 'View' }));
    fireEvent.click(await screen.findByRole('button', { name: /open retained image/i }));
    await waitFor(() => {
      expect(screen.getByAltText('Original Upload')).toHaveAttribute('src', artifactUrl);
    });

    fireEvent.click(within(screen.getByRole('navigation', { name: /main navigation/i }))
      .getByRole('link', { name: 'History' }));
    await screen.findByRole('button', { name: /delete sample\.jpg/i });
    fireEvent.click(screen.getByRole('button', { name: /delete sample\.jpg/i }));
    await waitFor(() => {
      expect(screen.queryByText('sample.jpg')).not.toBeInTheDocument();
      expect(screen.getByText(/no history yet/i)).toBeInTheDocument();
    });

    expect(record).toBeNull();
    expect(localStorage.getItem(appConfig.storageKeys.history)).toContain('legacy-local-1');
    expect(requests.length).toBeGreaterThanOrEqual(5);
    expect(requests.every((config) => {
      const authorization = typeof config.headers?.get === 'function'
        ? config.headers.get('Authorization')
        : config.headers?.Authorization;
      return authorization === 'Bearer verified-test-token';
    })).toBe(true);
  });
});
