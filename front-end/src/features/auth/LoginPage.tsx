import { useState } from 'react';
import type { FormEvent } from 'react';
import { Navigate, useLocation, useNavigate } from 'react-router';
import { apiConfig } from '../../api/config';
import { Button } from '../../components/ui/Button';
import { Field, FormError, Input } from '../../components/ui/Field';
import { homeFor, useAuth } from './authContext';

export function LoginPage() {
  const auth = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [missing, setMissing] = useState<{ username?: string; password?: string }>({});
  const [busy, setBusy] = useState(false);

  const from = (location.state as { from?: string } | null)?.from;

  if (auth.status === 'signedIn') return <Navigate to={from ?? homeFor(auth.user?.role)} replace />;

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const gaps = {
      username: username.trim() ? undefined : 'Enter your username.',
      password: password ? undefined : 'Enter your password.',
    };
    setMissing(gaps);
    if (gaps.username || gaps.password) return;
    setBusy(true);
    setError(null);
    try {
      await auth.login(username, password);
      navigate(from ?? '/', { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign-in failed.');
      setBusy(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-console p-4 text-ink">
      <form onSubmit={handleSubmit} className="w-full max-w-[340px] border border-line bg-plate">
        <div className="border-b border-line px-4 py-3 text-[10px] uppercase tracking-[0.16em] text-dim">
          Hand–object tracking · Sign in
        </div>
        <div className="space-y-4 p-4">
          <Field label="Username" error={missing.username}>
            <Input
              autoFocus
              autoComplete="username"
              value={username}
              onChange={(e) => {
                setUsername(e.target.value);
                setMissing((m) => ({ ...m, username: undefined }));
              }}
            />
          </Field>
          <Field label="Password" error={missing.password}>
            <Input
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => {
                setPassword(e.target.value);
                setMissing((m) => ({ ...m, password: undefined }));
              }}
            />
          </Field>
          <FormError message={error} />
          <Button type="submit" className="w-full" disabled={busy}>
            {busy ? 'Signing in…' : 'Sign in'}
          </Button>
          {apiConfig.dataBackend === 'mock' && (
            <p className="text-[11px] text-dim">
              Browser-storage mode. First sign-in: admin / admin123 — change it under Change
              password.
            </p>
          )}
        </div>
      </form>
    </div>
  );
}
