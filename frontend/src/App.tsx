import React from "react";
import { JobDrawer } from "./components/JobDrawer";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { useStudio } from "./store/studio";
import { ControlHdrWorkspace } from "./workspaces/ControlHdrWorkspace";
import { CreateWorkspace } from "./workspaces/CreateWorkspace";
import { EditAudioWorkspace } from "./workspaces/EditAudioWorkspace";
import { LibraryWorkspace } from "./workspaces/LibraryWorkspace";
import { ModelsWorkspace } from "./workspaces/ModelsWorkspace";
import { TrainWorkspace } from "./workspaces/TrainWorkspace";

export const App: React.FC = () => {
  const { workspace } = useStudio();

  return (
    <div className="h-screen w-screen flex overflow-hidden">
      <Sidebar />
      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <TopBar />
        <main className="flex-1 overflow-y-auto px-6 py-5">
          {workspace === "create" && <CreateWorkspace />}
          {workspace === "edit" && <EditAudioWorkspace />}
          {workspace === "control" && <ControlHdrWorkspace />}
          {workspace === "train" && <TrainWorkspace />}
          {workspace === "library" && <LibraryWorkspace />}
          {workspace === "models" && <ModelsWorkspace />}
        </main>
      </div>
      <JobDrawer />
    </div>
  );
};

export default App;
