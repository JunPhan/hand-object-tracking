import type { DetectionBox } from '../../../api/types';

// Standard COCO-17 skeleton edges.
const COCO17_EDGES: [number, number][] = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6],
];
// Keypoints below this confidence are not drawn.
const KEYPOINT_CONF = 0.3;

// skeleton: bones and joints; without it only each person's box and label
// (less to look at on a busy wall). Where items were taken and went is
// ItemTrails' job.
export function PeopleOverlay({ boxes, skeleton = true }: { boxes?: DetectionBox[]; skeleton?: boolean }) {
  if (!boxes?.length) return null;
  return (
    <>
      {skeleton && (
        <svg
          viewBox="0 0 1 1"
          preserveAspectRatio="none"
          className="pointer-events-none absolute inset-0 h-full w-full"
        >
          {boxes.map((box, i) =>
            COCO17_EDGES.map(([a, b]) => {
              const kp = box.keypoints;
              if (kp[a][2] <= KEYPOINT_CONF || kp[b][2] <= KEYPOINT_CONF) return null;
              return (
                <line
                  key={`${box.trackId ?? `p${i}`}-${a}-${b}`}
                  x1={kp[a][0]}
                  y1={kp[a][1]}
                  x2={kp[b][0]}
                  y2={kp[b][1]}
                  stroke="var(--color-ink)"
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                />
              );
            }),
          )}
        </svg>
      )}
      {boxes.map((box, i) => (
        <div
          key={box.trackId ?? `p${i}`}
          className="pointer-events-none absolute border-2 border-ink"
          style={{
            left: `${box.x1 * 100}%`,
            top: `${box.y1 * 100}%`,
            width: `${(box.x2 - box.x1) * 100}%`,
            height: `${(box.y2 - box.y1) * 100}%`,
          }}
        >
          {/* small type, like the items' labels: a crowded picture's labels covered the people */}
          <span className="absolute -top-3 left-0 whitespace-nowrap bg-ink px-0.5 text-[8px] leading-tight font-bold text-black">
            {box.trackId !== null ? `#${box.trackId}` : '#…'}
          </span>
          {skeleton &&
            box.keypoints.map(([x, y, c], k) =>
              c > KEYPOINT_CONF ? (
                <span
                  key={k}
                  className="absolute h-1.5 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink"
                  style={{
                    left: `${((x - box.x1) / (box.x2 - box.x1)) * 100}%`,
                    top: `${((y - box.y1) / (box.y2 - box.y1)) * 100}%`,
                  }}
                />
              ) : null,
            )}
        </div>
      ))}
    </>
  );
}
