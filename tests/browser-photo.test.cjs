const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync(require("node:path").join(__dirname, "../frontend/index.html"), "utf8");
const source = html.match(/<script type="module">([\s\S]*?)<\/script>/)[1].replace(/^\s*import.*$/gm, "");
function fixture({top=2, score=.9, hand=true}={}) {
  const nodes = new Map();
  const node = () => ({textContent:"",value:"",files:[],style:{},events:{},classList:{remove(){},toggle(){}},
    addEventListener(k, cb){this.events[k]=cb;},pause(){}});
  const get = (id) => {if(!nodes.has(id)) nodes.set(id,node());return nodes.get(id);};
  const document = {getElementById:get,addEventListener(){},createElement(){return {getContext(){return {drawImage(){}};}};}};
  const calls = {create:0,revoke:0,image:0,dispose:0};
  const scores = Array(26).fill(0); scores[top]=score; scores[(top+1)%26]=.07;
  const model={inputs:[{shape:[null,63]}],outputs:[{shape:[null,26]}],predict(){return {
    async data(){return scores;},dispose(){calls.dispose++;}
  };}};
  const tf={ready:async()=>{},layers:{Layer:class {}},serialization:{registerClass(){}},
    loadLayersModel:async()=>model,tensor2d:()=>({dispose(){calls.dispose++;}})};
  const HandLandmarker={async createFromOptions(_,opts){
    if(opts.runningMode==="IMAGE") calls.image++;
    return {detect(){return {landmarks:hand?[Array.from({length:21},(_,i)=>({x:i,y:i,z:0}))]:[]};}};
  }};
  const localStorage={getItem(){return null;},setItem(){}};
  const window={addEventListener(){}};
  class Image {naturalWidth=640;naturalHeight=480;async decode() {}}
  const URL={createObjectURL(){calls.create++;return "blob:photo";},revokeObjectURL(){calls.revoke++;}};
  const context={document,window,localStorage,tf,HandLandmarker,FilesetResolver:{async forVisionTasks(){return {};}},
    Image,URL,console};
  const ready=vm.runInNewContext(source,context);
  return {get,calls,ready,async upload(file={type:"image/png",size:123}) {
    this.get("imageInput").files=[file];
    await this.get("imageInput").events.change();
  }};
}
test("photo picker runs local image inference, shows three scores and offers manual add", async () => {
  const f=fixture();await f.ready;await f.upload();
  assert.equal(f.get("predictionLetter").textContent,"C");
  assert.equal(f.get("top2Label").textContent,"Letter D");
  assert.equal(f.get("addBtn").disabled,false);
  assert.equal(f.calls.image,1);
  assert.equal(f.calls.revoke,1);
  assert.equal(f.calls.dispose,2);
  f.get("addBtn").events.click();
  assert.equal(f.get("sentenceText").textContent,"C");
});
test("no hand, weak scores and a motion letter keep the add action disabled", async () => {
  for (const cfg of [{hand:false},{score:.45},{top:9},{top:25}]) {
    const f=fixture(cfg);await f.ready;await f.upload();
    assert.equal(f.get("addBtn").disabled,true);
    assert.equal(f.calls.revoke,1);
  }
});
test("unsupported file does not create a blob URL or invoke detection", async () => {
  const f=fixture();await f.ready;await f.upload({type:"image/svg+xml",size:123});
  assert.equal(f.calls.create,0);
  assert.equal(f.calls.image,0);
  assert.match(f.get("translationText").textContent,/JPEG/);
});
