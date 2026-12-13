// Stream a pcap (Linux SLL or Ethernet) from stdin; for GTP-U (UDP 2152) packets,
// aggregate inner-IP features per (second, direction, TEID).
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#define MAXK 512
#define HS 4096
typedef struct { uint32_t teid, ueip, dir; long pk,by,pay,syn,synack,ackonly,rst,fin,psh,udp,icmp,oth,small,nonue,p80,p443,p21,p22,p53,vpk,vby;
  uint32_t hdip[HS],hdport[HS],hsport[HS]; int ndip,ndport,nsport; } K;
static K ks[MAXK]; static int nk=0; static long cursec=-1; static uint32_t victim=(192u<<24)|(168u<<16)|10u;
static int hins(uint32_t*h,int*n,uint32_t v){ v+=1; uint32_t i=(v*2654435761u)&(HS-1); for(int c=0;c<HS;c++){ if(h[i]==v) return 0; if(!h[i]){ if(*n>=HS/2) return 0; h[i]=v; (*n)++; return 1;} i=(i+1)&(HS-1);} return 0;}
static void flush(){ for(int i=0;i<nk;i++){K*k=&ks[i];
  printf("%ld,%u,%u.%u.%u.%u,%u,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%d,%d,%d\n",cursec,k->dir,
   k->ueip>>24,(k->ueip>>16)&255,(k->ueip>>8)&255,k->ueip&255,k->teid,k->pk,k->by,k->pay,k->syn,k->synack,k->ackonly,k->rst,k->fin,k->psh,
   k->udp,k->icmp,k->oth,k->small,k->nonue,k->p80,k->p443,k->p21,k->p22,k->p53,k->vpk,k->vby,k->ndip,k->ndport,k->nsport);} memset(ks,0,sizeof(K)*nk); nk=0; }
static inline uint32_t be32(const uint8_t*p){return (p[0]<<24)|(p[1]<<16)|(p[2]<<8)|p[3];}
static inline uint16_t be16(const uint8_t*p){return (p[0]<<8)|p[1];}
int main(int argc,char**argv){ uint32_t gnb=0; // outer IP of gNB, packets from it are uplink
  if(argc>1){unsigned a,b,c,d; sscanf(argv[1],"%u.%u.%u.%u",&a,&b,&c,&d); gnb=(a<<24)|(b<<16)|(c<<8)|d;}
  uint8_t gh[24]; if(fread(gh,1,24,stdin)!=24) return 1; uint32_t magic=*(uint32_t*)gh; int swap=0, nano=0;
  if(magic==0xa1b2c3d4){} else if(magic==0xa1b23c4d){nano=1;} else if(magic==0xd4c3b2a1||magic==0x4d3cb2a1){swap=1; nano=(magic==0x4d3cb2a1);} else {fprintf(stderr,"bad magic\n");return 1;}
  uint32_t lt=*(uint32_t*)(gh+20); if(swap) lt=__builtin_bswap32(lt);
  static uint8_t buf[262144]; uint8_t rh[16]; long npk=0,ngtp=0;
  printf("sec,dir,ueip,teid,pk,by,pay,syn,synack,ackonly,rst,fin,psh,udp,icmp,oth,small,nonue,p80,p443,p21,p22,p53,vpk,vby,ndip,ndport,nsport\n");
  while(fread(rh,1,16,stdin)==16){ uint32_t ts=*(uint32_t*)rh, incl=*(uint32_t*)(rh+8), orig=*(uint32_t*)(rh+12);
    if(swap){ts=__builtin_bswap32(ts);incl=__builtin_bswap32(incl);orig=__builtin_bswap32(orig);} (void)nano;
    if(incl>sizeof(buf)){fprintf(stderr,"bad incl %u\n",incl);return 2;} if(fread(buf,1,incl,stdin)!=incl) break; npk++;
    int off = (lt==113)?16:(lt==1)?14:(lt==276)?20:0; if(lt==113){ if(be16(buf+14)!=0x0800) continue;} else if(lt==1){ if(be16(buf+12)!=0x0800) continue;}
    const uint8_t*ip=buf+off; if((int)incl<off+20||(ip[0]>>4)!=4) continue; int ihl=(ip[0]&15)*4; if(ip[9]!=17) continue;
    const uint8_t*u=ip+ihl; if(u+8>buf+incl) continue; if(be16(u)!=2152&&be16(u+2)!=2152) continue;
    const uint8_t*g=u+8; if(g+8>buf+incl) continue; if((g[0]>>5)!=1||g[1]!=0xff) continue; uint32_t teid=be32(g+4); int goff=8;
    if(g[0]&7){ goff=12; uint8_t nx=g[11]; while(nx && (g[0]&4)){ int ln=g[goff]*4; if(ln<=0||g+goff+ln>buf+incl) break; nx=g[goff+ln-1]; goff+=ln; } }
    const uint8_t*ii=g+goff; if(ii+20>buf+incl||(ii[0]>>4)!=4) continue; ngtp++;
    uint32_t osrc=be32(ip+12); int dir = gnb? (osrc==gnb?0:1) : 0; // 0=uplink,1=downlink
    uint32_t isrc=be32(ii+12), idst=be32(ii+16); uint32_t ue = dir==0? isrc: idst; uint32_t peer= dir==0? idst: isrc;
    int ilen=be16(ii+2); int iihl=(ii[0]&15)*4; int pr=ii[9]; const uint8_t*l4=ii+iihl;
    if((long)ts!=cursec){ if(cursec>=0) flush(); cursec=ts; }
    K*k=NULL; uint32_t key_ue = ((ue>>16)==((172u<<8)|16))? ue : 0; // spoofed/non-UE sources grouped as 0.0.0.0 under same TEID
    for(int i=0;i<nk;i++) if(ks[i].teid==teid&&ks[i].dir==(uint32_t)dir&&ks[i].ueip==key_ue){k=&ks[i];break;}
    if(!k){ if(nk>=MAXK) continue; k=&ks[nk++]; k->teid=teid;k->dir=dir;k->ueip=key_ue; }
    k->pk++; k->by+=ilen; if(ilen<100) k->small++; if(!key_ue) k->nonue++;
    hins(k->hdip,&k->ndip,peer); if(peer==victim){k->vpk++; k->vby+=ilen;}
    if(pr==6 && l4+14<=buf+incl){ uint8_t fl=l4[13]; int doff=(l4[12]>>4)*4; int pay=ilen-iihl-doff; if(pay<0)pay=0; k->pay+=pay;
      uint16_t sp=be16(l4),dp=be16(l4+2); uint16_t pp= dir==0? dp: sp; uint16_t lp= dir==0? sp: dp;
      hins(k->hdport,&k->ndport,pp); hins(k->hsport,&k->nsport,lp);
      if((fl&0x12)==0x02) k->syn++; if((fl&0x12)==0x12) k->synack++; if(fl&0x04) k->rst++; if(fl&0x01) k->fin++; if(fl&0x08) k->psh++;
      if(fl==0x10 && pay==0) k->ackonly++;
      if(pp==80) k->p80++; else if(pp==443) k->p443++; else if(pp==21) k->p21++; else if(pp==22) k->p22++; else if(pp==53) k->p53++; }
    else if(pr==17 && l4+8<=buf+incl){ k->udp++; uint16_t sp=be16(l4),dp=be16(l4+2); uint16_t pp= dir==0? dp: sp; uint16_t lp=dir==0?sp:dp; k->pay+=ilen-iihl-8;
      hins(k->hdport,&k->ndport,pp); hins(k->hsport,&k->nsport,lp); if(pp==53) k->p53++; }
    else if(pr==1) k->icmp++; else k->oth++;
  }
  if(cursec>=0) flush(); fprintf(stderr,"packets %ld gtp %ld\n",npk,ngtp); return 0; }
