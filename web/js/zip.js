// ZIP store method. PNG is already compressed, so the archive only adds file headers.
const crcTable = Uint32Array.from({ length: 256 }, (_, k) => {
  for (let i = 0; i < 8; i++) k = (k >>> 1) ^ (k & 1 ? 0xedb88320 : 0);
  return k;
});
function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) crc = (crc >>> 8) ^ crcTable[(crc ^ byte) & 255];
  return (crc ^ 0xffffffff) >>> 0;
}
function header(size, values) {
  const view = new DataView(new ArrayBuffer(size));
  for (const [offset, value, bytes = 2] of values) {
    if (bytes === 4) view.setUint32(offset, value, true);
    else view.setUint16(offset, value, true);
  }
  return view.buffer;
}
export async function zip(files) {
  const data = [], entries = [];
  let offset = 0, indexSize = 0;
  const encoder = new TextEncoder();
  for (const [filename, blob] of files) {
    const name = encoder.encode(filename);
    const length = blob.size;
    if (offset + length + 30 + name.length > 0xffffffff || files.length >= 0xffff) {
      throw new Error("批量文件超过 4 GiB，请分批导出。");
    }
    const checksum = crc32(new Uint8Array(await blob.arrayBuffer()));
    data.push(header(30, [[0,0x04034b50,4],[4,20],[6,0x0800],[12,33],[14,checksum,4],[18,length,4],[22,length,4],[26,name.length]]), name, blob);
    entries.push(header(46, [[0,0x02014b50,4],[4,20],[6,20],[8,0x0800],[14,33],[16,checksum,4],[20,length,4],[24,length,4],[28,name.length],[42,offset,4]]), name);
    indexSize += 46 + name.length;
    offset += 30 + name.length + length;
  }
  if (offset + indexSize > 0xffffffff) throw new Error("批量文件超过 4 GiB，请分批导出。");
  const end = header(22, [[0,0x06054b50,4],[8,files.length],[10,files.length],[12,indexSize,4],[16,offset,4]]);
  return new Blob([...data, ...entries, end], { type: "application/zip" });
}
