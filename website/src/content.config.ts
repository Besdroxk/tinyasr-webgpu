import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';

/** The repository's own documentation: one source for GitHub, npm and this site. */
export const collections = { docs: defineCollection({ loader: glob({ base: '../docs', pattern: '*.md' }) }) };
