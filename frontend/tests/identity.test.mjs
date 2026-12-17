import test from 'node:test';
import assert from 'node:assert/strict';
import {aviationPhotos,projectAuthor,demoTeam} from '../.test-build/identity.js';

test('project credit is distinct from illustrative staff',()=>{
 assert.equal(projectAuthor.name,'Khushi Sahu');
 assert.ok(demoTeam.every(p=>p.name!==projectAuthor.name));
 assert.equal(new Set(demoTeam.map(p=>p.name)).size,demoTeam.length);
});
test('illustrative roster covers both management and engineering',()=>{
 assert.deepEqual(new Set(demoTeam.map(p=>p.group)),new Set(['Management','Engineering']));
 assert.ok(demoTeam.every(p=>p.role&&p.responsibility));
});
test('three credited reference photographs have unique local names and source links',()=>{
 const photos=Object.values(aviationPhotos);
 assert.equal(photos.length,3);
 assert.equal(new Set(photos.map(p=>p.file)).size,3);
 for(const p of photos){assert.match(p.file,/^[a-z]+\.jpg$/); assert.match(p.url,/^https:\/\/upload\.wikimedia\.org\//);assert.match(p.source,/^https:\/\/commons\.wikimedia\.org\/wiki\/File:/);assert.ok(p.alt&&p.credit&&p.license); if(p.license.startsWith('CC'))assert.match(p.licenseUrl,/^https:\/\/creativecommons\.org\/licenses\//);}
});
