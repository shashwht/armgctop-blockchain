const { ethers } = require("hardhat");
const fs   = require("fs");
const path = require("path");

async function main() {
  const [deployer] = await ethers.getSigners();
  console.log("Deploying ARMGCTOPChain with:", deployer.address);

  const Contract = await ethers.getContractFactory("ARMGCTOPChain");
  const contract = await Contract.deploy();
  await contract.waitForDeployment();

  const address = await contract.getAddress();
  console.log("ARMGCTOPChain deployed to:", address);

  const abiDir = path.join(__dirname, "..", "abi");
  if (!fs.existsSync(abiDir)) fs.mkdirSync(abiDir);

  fs.writeFileSync(
    path.join(abiDir, "deployment.json"),
    JSON.stringify({ contractAddress: address, deployedAt: new Date().toISOString() }, null, 2)
  );

  const artifact = JSON.parse(fs.readFileSync(
    path.join(__dirname, "..", "artifacts", "contracts", "ARMGCTOPChain.sol", "ARMGCTOPChain.json")
  ));
  fs.writeFileSync(path.join(abiDir, "ARMGCTOPChain.json"), JSON.stringify(artifact.abi, null, 2));

  console.log("ABI and deployment info saved to abi/");
}

main().catch(e => { console.error(e); process.exitCode = 1; });
