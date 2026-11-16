import { useCallback, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { createAppApi } from '../../api/appApi';
import type { User } from '../../domain/types';
import { AuthContext, type AuthState } from './authContext';

const appApi = createAppApi();

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthState['status']>('loading');
  const [user, setUser] = useState<User | null>(null);

  // A stored session survives reloads until it is signed out, or the account
  // is locked or deleted.
  useEffect(() => {
    let active = true;
    appApi.auth.current().then(
      (current) => {
        if (!active) return;
        setUser(current);
        setStatus(current ? 'signedIn' : 'signedOut');
      },
      () => {
        if (active) setStatus('signedOut');
      },
    );
    return () => {
      active = false;
    };
  }, []);

  const login = useCallback(async (username: string, password: string) => {
    const signedIn = await appApi.auth.login(username, password);
    setUser(signedIn);
    setStatus('signedIn');
  }, []);

  const logout = useCallback(async () => {
    await appApi.auth.logout();
    setUser(null);
    setStatus('signedOut');
  }, []);

  const changePassword = useCallback(
    (oldPassword: string, newPassword: string) => appApi.auth.changePassword(oldPassword, newPassword),
    [],
  );

  const value = useMemo(
    () => ({ status, user, login, logout, changePassword }),
    [status, user, login, logout, changePassword],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
