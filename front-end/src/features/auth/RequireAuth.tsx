import type { ReactNode } from 'react';
import { Navigate, useLocation } from 'react-router';
import type { Permission } from '../../domain/permissions';
import { homeFor, useAuth, useCan } from './authContext';

// Signed-out visitors go to /login, which sends them back here afterwards.
export function RequireAuth({ children }: { children: ReactNode }) {
  const { status } = useAuth();
  const location = useLocation();
  if (status === 'loading') {
    return <div className="flex h-screen items-center justify-center bg-console text-[12px] text-dim">—</div>;
  }
  if (status === 'signedOut') {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }
  return children;
}

// A route the role may not open sends it to its own home page.
export function RequirePermission({ permission, children }: { permission: Permission; children: ReactNode }) {
  const { user } = useAuth();
  const allowed = useCan(permission);
  return allowed ? children : <Navigate to={homeFor(user?.role)} replace />;
}

export function HomeRedirect() {
  const { user } = useAuth();
  return <Navigate to={homeFor(user?.role)} replace />;
}
