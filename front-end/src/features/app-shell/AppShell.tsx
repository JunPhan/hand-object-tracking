import { useState } from 'react';
import { NavLink, Outlet, useNavigate } from 'react-router';
import { can, ROLE_LABEL, type Permission } from '../../domain/permissions';
import { ChangePasswordDialog } from '../auth/ChangePasswordDialog';
import { useAuth } from '../auth/authContext';
import { useClipLibrary } from '../clips/clipLibraryContext';
import { useCameraRegistry } from '../cameras/cameraRegistryContext';
import { useSensors } from '../sensors/sensorContext';

const NAV: { to: string; label: string; permission: Permission }[] = [
  { to: '/monitor', label: 'Monitor', permission: 'monitor.view' },
  { to: '/clips', label: 'Clips', permission: 'clips.view' },
  { to: '/cameras', label: 'Cameras', permission: 'cameras.view' },
  { to: '/sensors', label: 'Sensors', permission: 'sensors.view' },
  { to: '/accounts', label: 'Accounts', permission: 'users.manage' },
  { to: '/notifications', label: 'Notifications', permission: 'notify.manage' },
];

const linkClass = ({ isActive }: { isActive: boolean }) =>
  `flex items-center gap-2 px-4 py-2 text-[12px] uppercase tracking-[0.1em] ${
    isActive ? 'bg-console text-ink md:border-l md:border-ink' : 'text-dim hover:text-ink md:border-l md:border-transparent'
  }`;

// Sidebar + page. Below md the sidebar becomes a top bar (plan §8).
export function AppShell() {
  const auth = useAuth();
  const registry = useCameraRegistry();
  const library = useClipLibrary();
  const sensors = useSensors();
  const navigate = useNavigate();
  const [changingPassword, setChangingPassword] = useState(false);
  const role = auth.user?.role;
  // Cameras run on the server: signing out stops nothing, only this viewer.
  const monitoring = Object.values(registry.health).some((h) => h.state === 'live');

  const handleSignOut = async () => {
    await auth.logout();
    navigate('/login', { replace: true });
  };

  return (
    <div className="flex h-screen flex-col bg-console text-ink md:flex-row">
      <nav className="flex shrink-0 flex-wrap items-center border-b border-line bg-plate md:w-52 md:flex-col md:flex-nowrap md:items-stretch md:border-b-0 md:border-r">
        <div className="hidden px-4 py-3 text-[10px] uppercase tracking-[0.16em] text-dim md:block">
          Hand–object tracking
        </div>
        {NAV.filter((item) => can(role, item.permission)).map((item) => (
          <NavLink key={item.to} to={item.to} className={linkClass}>
            {item.label}
            {item.to === '/monitor' && monitoring && (
              <span
                title="Cameras live"
                className="ml-auto inline-block h-1.5 w-1.5 rounded-full bg-amber"
              />
            )}
            {item.to === '/sensors' && sensors.triggeredCount > 0 && (
              <span
                title={`${sensors.triggeredCount} triggered`}
                className="ml-auto inline-block h-1.5 w-1.5 rounded-full bg-alarm"
              />
            )}
            {item.to === '/clips' && library.pendingCount > 0 && (
              <span title="Not reviewed" className="ml-auto text-[11px] tabular-nums tracking-normal">
                {library.pendingCount}
              </span>
            )}
          </NavLink>
        ))}
        <div className="ml-auto flex items-center gap-3 px-4 py-2 md:ml-0 md:mt-auto md:flex-col md:items-stretch md:gap-2 md:border-t md:border-line md:py-3">
          <div className="text-[12px] text-ink">
            {auth.user?.fullName || auth.user?.username}
            <span className="ml-2 text-[10px] uppercase tracking-[0.12em] text-dim">
              {role ? ROLE_LABEL[role] : ''}
            </span>
          </div>
          <button
            type="button"
            onClick={() => setChangingPassword(true)}
            className="text-left text-[11px] text-dim hover:text-ink"
          >
            Change password
          </button>
          <button
            type="button"
            onClick={() => void handleSignOut()}
            className="text-left text-[11px] text-dim hover:text-ink"
          >
            Sign out
          </button>
        </div>
      </nav>

      <main className="min-h-0 min-w-0 flex-1 overflow-hidden">
        <Outlet />
      </main>

      {changingPassword && <ChangePasswordDialog onClose={() => setChangingPassword(false)} />}
    </div>
  );
}