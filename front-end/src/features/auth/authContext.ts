import { createContext, useContext } from 'react';
import { can, type Permission } from '../../domain/permissions';
import type { Role, User } from '../../domain/types';

export interface AuthState {
  status: 'loading' | 'signedOut' | 'signedIn';
  user: User | null;
  login: (username: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
  changePassword: (oldPassword: string, newPassword: string) => Promise<void>;
}

export const AuthContext = createContext<AuthState | null>(null);

export function useAuth(): AuthState {
  const auth = useContext(AuthContext);
  if (!auth) throw new Error('useAuth needs an AuthProvider above it');
  return auth;
}

export function useCan(permission: Permission): boolean {
  return can(useAuth().user?.role, permission);
}

// Where a role lands after sign-in, and where a blocked route sends it.
export function homeFor(role: Role | undefined): string {
  if (can(role, 'monitor.view')) return '/monitor';
  return can(role, 'clips.view') ? '/clips' : '/cameras';
}
