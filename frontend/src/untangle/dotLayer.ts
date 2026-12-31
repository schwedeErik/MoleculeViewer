/**
 * Draws the dots of the overlay and the trails behind them on the graphics card, where the
 * canvas of overlay.ts would be too slow. Lines, rings and marked dots stay there.
 */

/** Numbers of the attributes, the same in both programs. */
const PLACES = { a_from: 0, a_to: 1, a_size: 2 };
type Attribute = keyof typeof PLACES;

const VERTEX = `
precision highp float;
attribute vec2 a_from;
attribute vec2 a_to;
attribute float a_size;
uniform float u_moved;
uniform vec2 u_scale;
uniform vec2 u_shift;
uniform float u_base;
varying float v_size;
void main() {
  gl_Position = vec4(mix(a_from, a_to, u_moved) * u_scale + u_shift, 0.0, 1.0);
  v_size = a_size * u_base;
  // One pixel more for the soft edge.
  gl_PointSize = v_size + 1.0;
}`;
const FRAGMENT = `
precision mediump float;
uniform vec4 u_color;
varying float v_size;
void main() {
  float d = length(gl_PointCoord - 0.5) * (v_size + 1.0);
  gl_FragColor = u_color * clamp(0.5 * v_size + 0.5 - d, 0.0, 1.0);
}`;

/** A wedge from a dot's place on the map (thin end) to where it is now, from four corners. */
const TRAIL_VERTEX = `#version 300 es
precision highp float;
in vec2 a_from;
in vec2 a_to;
in float a_size;
uniform float u_moved;
uniform vec2 u_scale;
uniform vec2 u_shift;
uniform vec2 u_half; // of the canvas, in pixels
uniform float u_base;
out float v_across; // pixels from the middle line
out float v_wide;   // half the wedge's width here
void main() {
  vec2 start = (a_from * u_scale + u_shift) * u_half;
  vec2 end = (mix(a_from, a_to, u_moved) * u_scale + u_shift) * u_half;
  vec2 way = end - start;
  float far = length(way);
  float radius = 0.5 * a_size * u_base;
  v_across = 0.0;
  v_wide = 0.0;
  if (far <= radius) { // hidden under the dot
    gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
    return;
  }
  float at = float(gl_VertexID >> 1);
  v_wide = at * 0.7 * radius;
  // Half a pixel more for the soft edge.
  v_across = (float(gl_VertexID & 1) * 2.0 - 1.0) * (v_wide + 0.5);
  gl_Position = vec4((mix(start, end, at) + vec2(-way.y, way.x) / far * v_across) / u_half, 0.0, 1.0);
}`;
const TRAIL_FRAGMENT = `#version 300 es
precision highp float;
uniform vec4 u_color;
in float v_across;
in float v_wide;
out vec4 o_color;
void main() {
  // Where the wedge is thinner than a pixel it covers only a part of it.
  o_color = u_color * min(clamp(v_wide + 0.5 - abs(v_across), 0.0, 1.0), 2.0 * v_wide);
}`;

/** One group of dots or trails, in the order they are to be drawn. */
export type DotGroup = {
  group: number;
  /** "#rrggbb" */
  color: string;
  opacity: number;
  /** How far the dots are on their way, from 0 (map) to 1 (rearranged). */
  moved: number;
};

export class DotLayer {
  readonly canvas = document.createElement('canvas');
  private readonly gl: WebGL2RenderingContext;
  private readonly dots: WebGLProgram;
  private readonly trails: WebGLProgram;
  private readonly buffers: Record<Attribute, WebGLBuffer>;
  /** Positions are kept relative to this one, as the graphics card has fewer digits. */
  private origin: [number, number] = [0, 0];
  /** Dots of each group, which lie one group after another in the buffers. */
  private members: number[][] = [];
  private count = 0;

  /** Throws when the browser cannot provide it. */
  constructor() {
    const gl = this.canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: true });
    if (!gl) throw new Error('no WebGL 2');
    this.gl = gl;
    this.dots = this.program(VERTEX, FRAGMENT);
    this.trails = this.program(TRAIL_VERTEX, TRAIL_FRAGMENT);
    this.buffers = { a_from: gl.createBuffer()!, a_to: gl.createBuffer()!, a_size: gl.createBuffer()! };
    for (const place of Object.values(PLACES)) gl.enableVertexAttribArray(place);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  private program(vertex: string, fragment: string): WebGLProgram {
    const { gl } = this;
    const program = gl.createProgram()!;
    for (const [type, source] of [
      [gl.VERTEX_SHADER, vertex],
      [gl.FRAGMENT_SHADER, fragment]
    ] as const) {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    for (const [name, place] of Object.entries(PLACES)) gl.bindAttribLocation(program, place, name);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? 'shader');
    return program;
  }

  get lost(): boolean {
    return this.gl.isContextLost();
  }

  setDots(members: number[][], from: Float32Array, sizes: Float32Array) {
    this.members = members;
    this.count = sizes.length;
    this.origin = [from[0], from[1]];
    this.fill('a_from', from);
    const out = new Float32Array(this.count);
    let at = 0;
    for (const of of members) for (const i of of) out[at++] = sizes[i];
    this.upload('a_size', out, this.gl.STATIC_DRAW);
  }

  setTargets(to: Float32Array) {
    this.fill('a_to', to);
  }

  /** ``x`` and ``y``: factor and offset from map coordinates to CSS pixels. All dots lie over all trails. */
  draw(
    width: number,
    height: number,
    dpr: number,
    x: [number, number],
    y: [number, number],
    base: number,
    dots: DotGroup[],
    trails: DotGroup[]
  ) {
    const { gl, canvas, origin, members } = this;
    const [w, h] = [Math.round(width * dpr), Math.round(height * dpr)];
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const first: number[] = [];
    members.reduce((sum, of, g) => ((first[g] = sum), sum + of.length), 0);
    const each = (program: WebGLProgram, groups: DotGroup[], drawGroup: (from: number, count: number) => void) => {
      const at = (name: string) => gl.getUniformLocation(program, name);
      gl.useProgram(program);
      gl.uniform2f(at('u_scale'), (2 * x[0]) / width, (-2 * y[0]) / height);
      gl.uniform2f(at('u_shift'), (2 * (x[0] * origin[0] + x[1])) / width - 1, 1 - (2 * (y[0] * origin[1] + y[1])) / height);
      gl.uniform2f(at('u_half'), w / 2, h / 2);
      gl.uniform1f(at('u_base'), base * dpr);
      const [color, moved] = [at('u_color'), at('u_moved')];
      for (const { group, color: hex, opacity, moved: t } of groups) {
        const rgb = parseInt(hex.slice(1), 16);
        gl.uniform4f(
          color,
          (((rgb >> 16) & 255) / 255) * opacity,
          (((rgb >> 8) & 255) / 255) * opacity,
          ((rgb & 255) / 255) * opacity,
          opacity
        );
        gl.uniform1f(moved, t);
        drawGroup(first[group], members[group].length);
      }
    };
    if (trails.length) {
      // Trails that cross do not add up, or those of a large group would be one solid patch.
      gl.blendEquation(gl.MAX);
      each(this.trails, trails, (from, count) => {
        this.readFrom(from, 1);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
      });
      gl.blendEquation(gl.FUNC_ADD);
    }
    this.readFrom(0, 0);
    each(this.dots, dots, (from, count) => gl.drawArrays(gl.POINTS, from, count));
  }

  /** Read the buffers from this dot on: a new one for every corner (0) or for every four (1). */
  private readFrom(dot: number, divisor: 0 | 1) {
    const { gl, buffers } = this;
    for (const name of Object.keys(PLACES) as Attribute[]) {
      const numbers = name === 'a_size' ? 1 : 2;
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers[name]);
      gl.vertexAttribPointer(PLACES[name], numbers, gl.FLOAT, false, 0, 4 * numbers * dot);
      gl.vertexAttribDivisor(PLACES[name], divisor);
    }
  }

  destroy() {
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
    this.canvas.remove();
  }

  private fill(name: 'a_from' | 'a_to', places: Float32Array) {
    const out = new Float32Array(2 * this.count);
    let at = 0;
    for (const of of this.members) {
      for (const i of of) {
        out[at++] = places[2 * i] - this.origin[0];
        out[at++] = places[2 * i + 1] - this.origin[1];
      }
    }
    this.upload(name, out, this.gl.DYNAMIC_DRAW);
  }

  private upload(name: Attribute, data: Float32Array, use: number) {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.buffers[name]);
    this.gl.bufferData(this.gl.ARRAY_BUFFER, data, use);
  }
}
