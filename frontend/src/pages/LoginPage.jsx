import React, { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { ArrowLeft, Lock, Mail, ShieldCheck, Eye, EyeOff, Loader2 } from 'lucide-react';
import PageLayout from '../components/layout/PageLayout';
import { authService } from '../services/authService';
import { appConfig } from '../config/appConfig';
import GoogleSignInButton from '../components/auth/GoogleSignInButton';

const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export default function LoginPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const [form, setForm] = useState({ email: '', password: '' });
  const [accessToken, setAccessToken] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [errors, setErrors] = useState({});
  const [errorBanner, setErrorBanner] = useState('');
  const [loading, setLoading] = useState(false);

  const validate = () => {
    const newErrors = {};
    if (!form.email.trim()) {
      newErrors.email = 'Email address is required.';
    } else if (!EMAIL_REGEX.test(form.email.trim())) {
      newErrors.email = 'Please enter a valid email address (e.g., user@example.com).';
    }

    if (!form.password) {
      newErrors.password = 'Password is required.';
    }

    setErrors(newErrors);
    return Object.keys(newErrors).length === 0;
  };

  const handleChange = (event) => {
    const { name, value } = event.target;
    setForm((current) => ({ ...current, [name]: value }));
    if (errors[name]) {
      setErrors((prev) => ({ ...prev, [name]: '' }));
    }
    if (errorBanner) {
      setErrorBanner('');
    }
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setErrorBanner('');

    if (appConfig.isDemoMode && !validate()) {
      return;
    }
    if (!appConfig.isDemoMode && !accessToken.trim()) {
      setErrorBanner('Enter a bearer token issued by the configured identity provider.');
      return;
    }

    setLoading(true);

    try {
      if (appConfig.isDemoMode) {
        await authService.login(form.email.trim(), form.password);
      } else {
        await authService.loginWithToken(accessToken);
      }
      const redirectPath = location.state?.from?.pathname || '/analyze';
      if (redirectPath.startsWith('/') && !redirectPath.startsWith('//')) {
        navigate(redirectPath);
      } else {
        navigate('/analyze');
      }
    } catch (loginError) {
      setErrorBanner(loginError.message || 'Login failed. Please check your credentials.');
    } finally {
      setLoading(false);
    }
  };

  const handleGoogleCredential = async (credential) => {
    if (loading) return;
    setErrorBanner('');
    setLoading(true);
    try {
      await authService.loginWithGoogle(credential);
      const redirectPath = location.state?.from?.pathname || '/analyze';
      if (redirectPath.startsWith('/') && !redirectPath.startsWith('//')) {
        navigate(redirectPath);
      } else {
        navigate('/analyze');
      }
    } catch (loginError) {
      setErrorBanner(loginError.message || 'Google sign-in failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <PageLayout maxWidth="max-w-md">
      <div className="rounded-2xl border border-border bg-card p-6 sm:p-8 shadow-xl">
        <div className="mb-6 flex items-center justify-between gap-3">
          <div>
            <p className="text-[10px] font-mono uppercase tracking-[0.2em] text-slate-400">Prototype Access</p>
            <h1 className="mt-1 text-2xl font-bold text-slate-100">Sign In</h1>
          </div>
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-slate-100 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent-cyan rounded px-1.5 py-0.5"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Home
          </Link>
        </div>

        <div className="mb-6 rounded-xl border border-border bg-card-subtle p-3.5 text-xs text-slate-300">
          <div className="flex items-center gap-2 text-accent-cyan">
            <ShieldCheck className="h-4 w-4 shrink-0" />
            <span className="font-semibold uppercase tracking-wide text-[11px]">
              {appConfig.isDemoMode ? 'Demo Prototype Auth' : 'Verified Account Access'}
            </span>
          </div>
          <p className="mt-1 leading-relaxed text-slate-400 text-[11px]">
            {appConfig.isDemoMode
              ? 'Frontend simulation only. Credentials are validated locally and stored in session storage.'
              : 'Sign in with Google or provide a bearer JWT. Google credentials are verified by the backend, which issues an API token stored in session storage.'}
          </p>
        </div>

        {errorBanner && (
          <div
            role="alert"
            className="mb-5 rounded-lg border border-red-800/60 bg-red-950/30 px-3.5 py-2.5 text-xs text-red-300"
          >
            {errorBanner}
          </div>
        )}

        <form onSubmit={handleSubmit} noValidate className="space-y-4">
          {!appConfig.isDemoMode ? (
            <div className="space-y-1">
              <label htmlFor="login-token" className="block text-xs font-medium text-slate-300">
                Bearer Token
              </label>
              <textarea
                id="login-token"
                name="token"
                value={accessToken}
                onChange={(event) => {
                  setAccessToken(event.target.value);
                  setErrorBanner('');
                }}
                className="min-h-28 w-full rounded-lg border border-border bg-canvas px-3 py-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-accent-cyan focus:outline-none"
                placeholder="Paste your JWT access token"
                autoComplete="off"
                required
              />
            </div>
          ) : (
            <>
          <div className="space-y-1">
            <label htmlFor="login-email" className="block text-xs font-medium text-slate-300">
              Email Address
            </label>
            <div className="relative flex items-center rounded-lg border border-border bg-canvas focus-within:border-accent-cyan focus-within:ring-1 focus-within:ring-accent-cyan transition-colors">
              <Mail className="absolute left-3 h-4 w-4 text-slate-500 pointer-events-none" />
              <input
                id="login-email"
                type="email"
                name="email"
                value={form.email}
                onChange={handleChange}
                className="w-full bg-transparent pl-9 pr-3 py-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none"
                placeholder="forensics@university.edu"
                autoComplete="email"
                required
              />
            </div>
            {errors.email && (
              <p className="text-[11px] text-red-400 mt-1">{errors.email}</p>
            )}
          </div>

          <div className="space-y-1">
            <label htmlFor="login-password" className="block text-xs font-medium text-slate-300">
              Password
            </label>
            <div className="relative flex items-center rounded-lg border border-border bg-canvas focus-within:border-accent-cyan focus-within:ring-1 focus-within:ring-accent-cyan transition-colors">
              <Lock className="absolute left-3 h-4 w-4 text-slate-500 pointer-events-none" />
              <input
                id="login-password"
                type={showPassword ? 'text' : 'password'}
                name="password"
                value={form.password}
                onChange={handleChange}
                className="w-full bg-transparent pl-9 pr-10 py-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none"
                placeholder="Enter password"
                autoComplete="current-password"
                required
              />
              <button
                type="button"
                onClick={() => setShowPassword(!showPassword)}
                className="absolute right-2.5 p-1 text-slate-400 hover:text-slate-200 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-accent-cyan rounded"
                aria-label={showPassword ? 'Hide password' : 'Show password'}
              >
                {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
            {errors.password && (
              <p className="text-[11px] text-red-400 mt-1">{errors.password}</p>
            )}
          </div>
            </>
          )}

          <button
            type="submit"
            disabled={loading}
            className="w-full mt-2 rounded-lg bg-accent-cyan px-4 py-2.5 text-xs font-semibold text-slate-950 transition hover:bg-accent-cyan-light disabled:cursor-not-allowed disabled:opacity-60 flex items-center justify-center gap-2 shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-cyan"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin text-slate-950" />
                <span>Signing In...</span>
              </>
            ) : (
              <span>Sign In</span>
            )}
          </button>
        </form>

        {!appConfig.isDemoMode && (
          <>
            <div className="my-5 flex items-center gap-3 text-[10px] uppercase tracking-widest text-slate-500">
              <span className="h-px flex-1 bg-border" />
              or
              <span className="h-px flex-1 bg-border" />
            </div>
            <GoogleSignInButton
              disabled={loading}
              onCredential={handleGoogleCredential}
              onError={setErrorBanner}
            />
          </>
        )}

        {appConfig.isDemoMode ? (
          <p className="mt-6 text-center text-xs text-slate-400">
            Need prototype access?{' '}
            <Link
              to="/register"
              className="font-semibold text-accent-cyan hover:text-accent-cyan-light underline decoration-accent-cyan/30 underline-offset-4"
            >
              Create an Account
            </Link>
          </p>
        ) : (
          <p className="mt-6 text-center text-xs text-slate-400">
            Account creation is managed by your configured identity provider.
          </p>
        )}
      </div>
    </PageLayout>
  );
}
