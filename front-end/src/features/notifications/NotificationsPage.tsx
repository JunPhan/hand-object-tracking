import { useCallback, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { createAppApi } from '../../api/appApi';
import { Badge } from '../../components/ui/Badge';
import { Button } from '../../components/ui/Button';
import { Checkbox, Field, Input } from '../../components/ui/Field';
import { tableClass, tdClass, thClass } from '../../components/ui/table';
import type { NotifyKind, NotifyRecipient, NotifySettings, NotifyStatus } from '../../domain/types';

const appApi = createAppApi();

// What each kind of message is about (back-end/nvr/notify.py sends them).
const KIND_LABEL: Record<NotifyKind, string> = {
  gone: 'Carried out of every camera',
  after_hours: 'Picks after hours',
  sensor: 'Sensor triggered',
  system: 'System (camera down, disk, server)',
  digest: 'Daily digest',
};
const KINDS = Object.keys(KIND_LABEL) as NotifyKind[];

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="border-b border-line px-4 py-4">
      <div className="mb-3 text-[10px] uppercase tracking-[0.16em] text-dim">{title}</div>
      {children}
    </section>
  );
}

// Admin only. Who gets which Telegram messages; the bot token stays on the
// server (back-end/.env), this page never sees it.
export function NotificationsPage() {
  const [status, setStatus] = useState<NotifyStatus | null>(null);
  const [draft, setDraft] = useState<NotifySettings | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [manual, setManual] = useState({ name: '', chatId: '' });

  const load = useCallback(async () => {
    try {
      const s = await appApi.notify.get();
      setStatus(s);
      setDraft(s.settings);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load the notification settings.');
    }
  }, []);

  useEffect(() => {
    let active = true;
    appApi.notify.get().then(
      (s) => {
        if (!active) return;
        setStatus(s);
        setDraft(s.settings);
      },
      (err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : 'Could not load the notification settings.');
      },
    );
    return () => {
      active = false;
    };
  }, []);

  const dirty = useMemo(
    () => status != null && draft != null && JSON.stringify(status.settings) !== JSON.stringify(draft),
    [status, draft],
  );

  if (!draft || !status) {
    return (
      <div className="p-4 text-[12px] text-dim">
        {error ? <span className="text-alarm">{error}</span> : 'Loading notification settings…'}
      </div>
    );
  }

  const set = (patch: Partial<NotifySettings>) => setDraft({ ...draft, ...patch });
  const setRecipient = (id: string, patch: Partial<NotifyRecipient>) =>
    set({ recipients: draft.recipients.map((r) => (r.id === id ? { ...r, ...patch } : r)) });
  const listed = new Set(draft.recipients.map((r) => r.chatId));

  const addRecipient = (chatId: string, name: string) => {
    if (listed.has(chatId)) return;
    set({
      recipients: [
        ...draft.recipients,
        { id: chatId, name: name || chatId, chatId, kinds: ['gone', 'system', 'digest'], images: true, quietFrom: '', quietTo: '' },
      ],
    });
  };

  const manualProblem = !/^-?\d+$/.test(manual.chatId.trim())
    ? 'Type the chat id: digits (a group starts with -). The bot replies with it to /start.'
    : listed.has(manual.chatId.trim())
      ? 'That chat is already in the list.'
      : null;

  const save = async () => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const s = await appApi.notify.save(draft);
      setStatus(s);
      setDraft(s.settings);
      setNotice('Saved.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save.');
    } finally {
      setBusy(false);
    }
  };

  const test = async (recipientId?: string) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const results = await appApi.notify.test(recipientId);
      const failed = results.filter((r) => !r.ok);
      setNotice(
        results.length === 0
          ? 'Nobody to send to yet.'
          : failed.length
            ? `Not delivered: ${failed.map((r) => `${r.name} (${r.error})`).join('; ')}`
            : `Sent to ${results.map((r) => r.name).join(', ')}.`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not send.');
    } finally {
      setBusy(false);
    }
  };

  const noToken = status.tokenSet ? null : 'No bot token on the server yet (see the steps above).';
  const unsaved = dirty ? 'Save the changes first: the test uses the saved list.' : null;
  const nobody = status.settings.recipients.length === 0 ? 'No recipient saved yet: add one, then Save.' : null;

  return (
    <div className="h-full overflow-y-auto">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-3">
        <div className="flex items-center gap-3">
          <span className="text-[10px] uppercase tracking-[0.16em] text-dim">Notifications · Telegram</span>
          {status.bot ? (
            <Badge tone="dim">@{status.bot.username}</Badge>
          ) : (
            <Badge tone="alarm">{status.tokenSet ? 'bot not reachable' : 'no bot token'}</Badge>
          )}
        </div>
        <div className="flex gap-2">
          <Button variant="ghost" onClick={() => void load()} disabled={busy}>
            Reload
          </Button>
          <Button
            onClick={() => void save()}
            disabled={busy}
            disabledReason={dirty ? null : 'Nothing changed since the last save.'}
          >
            {busy ? 'Working…' : 'Save'}
          </Button>
        </div>
      </div>

      {error && <div className="border-b border-line bg-alarm/10 px-4 py-2 text-[12px] text-alarm">{error}</div>}
      {notice && <div className="border-b border-line px-4 py-2 text-[12px] text-ink">{notice}</div>}
      {status.error && (
        <div className="border-b border-line px-4 py-2 text-[12px] text-alarm">Telegram: {status.error}</div>
      )}

      {!status.tokenSet && (
        <Section title="Set up the bot">
          <ol className="list-decimal space-y-1 pl-5 text-[12px] text-ink">
            <li>In Telegram, talk to @BotFather: /newbot, choose a name, copy the token it gives.</li>
            <li>
              Put it in <code className="text-amber">back-end/.env</code> as{' '}
              <code className="text-amber">TELEGRAM_BOT_TOKEN=…</code> (never committed), then restart server.py.
            </li>
            <li>Each person (or a group with the bot in it) sends /start to the bot; they show up below to add.</li>
          </ol>
        </Section>
      )}

      <Section title="What is sent">
        <div className="space-y-3 text-[12px]">
          <Checkbox
            label="Send notifications"
            checked={draft.enabled}
            onChange={(e) => set({ enabled: e.target.checked })}
          />
          <div className="grid max-w-3xl grid-cols-2 gap-3 md:grid-cols-4">
            <Field label="After hours from">
              <Input
                type="time"
                value={draft.afterHours.from}
                onChange={(e) => set({ afterHours: { ...draft.afterHours, from: e.target.value } })}
              />
            </Field>
            <Field label="After hours to">
              <Input
                type="time"
                value={draft.afterHours.to}
                onChange={(e) => set({ afterHours: { ...draft.afterHours, to: e.target.value } })}
              />
            </Field>
            <Field label="Daily digest at" hint="Empty: no digest">
              <Input type="time" value={draft.digestAt} onChange={(e) => set({ digestAt: e.target.value })} />
            </Field>
            <Field label="Camera down after (min)">
              <Input
                type="number"
                min={1}
                max={120}
                value={draft.offlineMinutes}
                onChange={(e) => set({ offlineMinutes: Number(e.target.value) })}
              />
            </Field>
            <Field label="Disk warning under (GB)">
              <Input
                type="number"
                min={1}
                value={draft.diskMinGb}
                onChange={(e) => set({ diskMinGb: Number(e.target.value) })}
              />
            </Field>
            <Field label="Same alert at most every (min)" hint="Per camera / sensor; the rest is counted">
              <Input
                type="number"
                min={0}
                max={240}
                value={draft.cooldownMinutes}
                onChange={(e) => set({ cooldownMinutes: Number(e.target.value) })}
              />
            </Field>
          </div>
          <Checkbox
            label="Weekends count as after hours"
            checked={draft.afterHours.weekends}
            onChange={(e) => set({ afterHours: { ...draft.afterHours, weekends: e.target.checked } })}
          />
          <p className="text-[11px] text-dim">
            Single picks and put-downs are never sent (too many, some wrong): the daily digest counts them. Pictures and
            clips go to Telegram's servers; give a recipient text only if they should not leave the lab.
          </p>
        </div>
      </Section>

      <Section title={`Recipients · ${draft.recipients.length}`}>
        {draft.recipients.length === 0 ? (
          <div className="text-[12px] text-dim">Nobody yet: add a chat below.</div>
        ) : (
          <table className={tableClass}>
            <thead>
              <tr>
                <th className={thClass}>Name</th>
                <th className={thClass}>Chat</th>
                <th className={thClass}>Receives</th>
                <th className={thClass}>Pictures</th>
                <th className={thClass}>Quiet hours</th>
                <th className={thClass} />
              </tr>
            </thead>
            <tbody>
              {draft.recipients.map((r) => (
                <tr key={r.id}>
                  <td className={tdClass}>
                    <Input value={r.name} onChange={(e) => setRecipient(r.id, { name: e.target.value })} />
                  </td>
                  <td className={`${tdClass} text-dim`}>{r.chatId}</td>
                  <td className={tdClass}>
                    <div className="space-y-1">
                      {KINDS.map((k) => (
                        <Checkbox
                          key={k}
                          label={KIND_LABEL[k]}
                          checked={r.kinds.includes(k)}
                          onChange={(e) =>
                            setRecipient(r.id, {
                              kinds: e.target.checked ? [...r.kinds, k] : r.kinds.filter((x) => x !== k),
                            })
                          }
                        />
                      ))}
                    </div>
                  </td>
                  <td className={tdClass}>
                    <Checkbox
                      label={r.images ? 'Pictures, clips' : 'Text only'}
                      checked={r.images}
                      onChange={(e) => setRecipient(r.id, { images: e.target.checked })}
                    />
                  </td>
                  <td className={tdClass}>
                    <div className="flex items-center gap-1">
                      <Input
                        type="time"
                        value={r.quietFrom}
                        onChange={(e) => setRecipient(r.id, { quietFrom: e.target.value })}
                      />
                      <span className="text-dim">–</span>
                      <Input
                        type="time"
                        value={r.quietTo}
                        onChange={(e) => setRecipient(r.id, { quietTo: e.target.value })}
                      />
                    </div>
                  </td>
                  <td className={`${tdClass} text-right`}>
                    <div className="flex justify-end gap-2">
                      <Button
                        variant="ghost"
                        onClick={() => void test(r.id)}
                        disabled={busy}
                        disabledReason={noToken ?? unsaved}
                      >
                        Test
                      </Button>
                      <Button
                        variant="danger"
                        onClick={() => set({ recipients: draft.recipients.filter((x) => x.id !== r.id) })}
                      >
                        Remove
                      </Button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>

      <Section title="Add a chat">
        <div className="space-y-3">
          {status.chats.length > 0 ? (
            <div className="space-y-1">
              <div className="text-[11px] text-dim">Wrote to the bot lately:</div>
              {status.chats.map((c) => (
                <div key={c.chatId} className="flex items-center gap-3 text-[12px]">
                  <span className="text-ink">{c.name}</span>
                  <span className="text-dim">{c.chatId}</span>
                  <Button
                    variant="ghost"
                    onClick={() => addRecipient(c.chatId, c.name)}
                    disabledReason={listed.has(c.chatId) ? 'Already a recipient.' : null}
                  >
                    Add
                  </Button>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-[11px] text-dim">
              Nobody wrote to the bot since the server started. Send it /start, then press Reload.
            </div>
          )}
          <div className="flex max-w-xl items-end gap-2">
            <Field label="Name">
              <Input value={manual.name} onChange={(e) => setManual({ ...manual, name: e.target.value })} />
            </Field>
            <Field label="Chat id">
              <Input value={manual.chatId} onChange={(e) => setManual({ ...manual, chatId: e.target.value })} />
            </Field>
            <Button
              variant="ghost"
              onClick={() => {
                addRecipient(manual.chatId.trim(), manual.name.trim());
                setManual({ name: '', chatId: '' });
              }}
              disabledReason={manualProblem}
            >
              Add
            </Button>
          </div>
          <div className="flex items-center gap-3">
            <Button
              onClick={() => void save()}
              disabled={busy}
              disabledReason={dirty ? null : 'Nothing changed since the last save.'}
            >
              {busy ? 'Working…' : 'Save'}
            </Button>
            <Button
              variant="ghost"
              onClick={() => void test()}
              disabled={busy}
              disabledReason={noToken ?? unsaved ?? nobody}
            >
              Send a test to everyone
            </Button>
            {dirty && <span className="text-[11px] text-amber">Unsaved changes: press Save</span>}
          </div>
        </div>
      </Section>
    </div>
  );
}
