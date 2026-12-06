export const entries = {
  "pixi.js (Application, Sprite, ParticleContainer, Particle, Texture)":
    `import {Application, Sprite, ParticleContainer, Particle, Texture} from "pixi.js";
     console.log(Application, Sprite, ParticleContainer, Particle, Texture);`,
  "deck.gl (Deck, ScatterplotLayer, BitmapLayer)":
    `import {Deck} from "@deck.gl/core"; import {ScatterplotLayer, BitmapLayer} from "@deck.gl/layers";
     console.log(Deck, ScatterplotLayer, BitmapLayer);`,
  "regl": `import regl from "regl"; console.log(regl);`,
  "twgl.js": `import * as twgl from "twgl.js"; console.log(twgl.createProgramInfo, twgl.drawBufferInfo);`,
  "apache-arrow (tableFromIPC)": `import {tableFromIPC} from "apache-arrow"; console.log(tableFromIPC);`,
  "@msgpack/msgpack (decode)": `import {decode} from "@msgpack/msgpack"; console.log(decode);`,
  "flatbuffers (ByteBuffer)": `import {ByteBuffer} from "flatbuffers"; console.log(ByteBuffer);`,
  "protobufjs/minimal (Reader)": `import pb from "protobufjs/minimal.js"; console.log(pb.Reader);`,
  "zustand/vanilla (createStore)": `import {createStore} from "zustand/vanilla"; console.log(createStore);`,
  "zustand (create, React hook; react external)": `import {create} from "zustand"; console.log(create);`,
  "@reduxjs/toolkit (configureStore, createSlice)":
    `import {configureStore, createSlice} from "@reduxjs/toolkit"; console.log(configureStore, createSlice);`,
  "@preact/signals-core (signal, computed, effect)":
    `import {signal, computed, effect} from "@preact/signals-core"; console.log(signal, computed, effect);`,
};
