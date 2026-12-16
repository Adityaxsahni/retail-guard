/** Mounting points a 3D camera view can be drawn from (kept apart from world.ts so pages need no three.js). */
export type Angle = 'front' | 'corner' | 'overhead';

export const ANGLES: { id: Angle; label: string }[] = [
  { id: 'front', label: 'wall camera' },
  { id: 'corner', label: 'corner dome' },
  { id: 'overhead', label: 'ceiling, looking down' },
];
