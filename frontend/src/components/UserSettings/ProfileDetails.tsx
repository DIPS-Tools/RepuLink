import { zodResolver } from "@hookform/resolvers/zod"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { useEffect, useState } from "react"
import { useForm } from "react-hook-form"
import { z } from "zod"

import { type ProfileDetailsUpdate, UsersService } from "@/client"
import { Button } from "@/components/ui/button"
import {
  Form,
  FormControl,
  FormField,
  FormItem,
  FormLabel,
  FormMessage,
} from "@/components/ui/form"
import { Input } from "@/components/ui/input"
import { LoadingButton } from "@/components/ui/loading-button"
import useCustomToast from "@/hooks/useCustomToast"
import { cn } from "@/lib/utils"
import { handleError } from "@/utils"

const formSchema = z.object({
  organization: z.string().min(1, { message: "Organization is required" }),
  incorporation: z.string().min(1, { message: "Incorporation is required" }),
  address: z.string().min(1, { message: "Address is required" }),
  vat_no: z.string().min(1, { message: "VAT number is required" }),
  position_title: z.string().min(1, { message: "Position title is required" }),
  phone: z.string().min(1, { message: "Phone is required" }),
})

type FormData = z.infer<typeof formSchema>

const FIELDS: { name: keyof FormData; label: string }[] = [
  { name: "organization", label: "Organization" },
  { name: "incorporation", label: "Incorporation" },
  { name: "address", label: "Address" },
  { name: "vat_no", label: "VAT Number" },
  { name: "position_title", label: "Position Title" },
  { name: "phone", label: "Phone" },
]

const ProfileDetails = () => {
  const queryClient = useQueryClient()
  const { showSuccessToast, showErrorToast } = useCustomToast()
  const [editMode, setEditMode] = useState(false)

  const { data: profile, isLoading, error } = useQuery({
    queryKey: ["profile-details"],
    queryFn: () => UsersService.readProfileDetailsMe(),
  })

  const form = useForm<FormData>({
    resolver: zodResolver(formSchema),
    mode: "onBlur",
    criteriaMode: "all",
    defaultValues: {
      organization: "",
      incorporation: "",
      address: "",
      vat_no: "",
      position_title: "",
      phone: "",
    },
  })

  useEffect(() => {
    if (profile) {
      form.reset(profile)
    }
  }, [profile, form])

  const toggleEditMode = () => setEditMode(!editMode)

  const mutation = useMutation({
    mutationFn: (data: ProfileDetailsUpdate) =>
      UsersService.updateProfileDetailsMe({ requestBody: data }),
    onSuccess: () => {
      showSuccessToast("Profile details updated successfully")
      toggleEditMode()
    },
    onError: handleError.bind(showErrorToast),
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: ["profile-details"] })
    },
  })

  const onSubmit = (data: FormData) => {
    const updateData: ProfileDetailsUpdate = {}
    for (const { name } of FIELDS) {
      if (data[name] !== profile?.[name]) {
        updateData[name] = data[name]
      }
    }
    mutation.mutate(updateData)
  }

  const onCancel = () => {
    form.reset(profile)
    toggleEditMode()
  }

  if (isLoading) {
    return (
      <div className="max-w-md">
        <h3 className="text-lg font-semibold py-4">Profile Details</h3>
        <p className="text-sm text-muted-foreground">Loading...</p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="max-w-md">
        <h3 className="text-lg font-semibold py-4">Profile Details</h3>
        <p className="text-sm text-destructive">
          Could not load profile details: {error.message}
        </p>
      </div>
    )
  }

  return (
    <div className="max-w-md">
      <h3 className="text-lg font-semibold py-4">Profile Details</h3>
      <p className="text-sm text-muted-foreground -mt-2 mb-2">
        Collected when you signed up. Changes here update your account in the
        identity system, not just RepuLink.
      </p>
      <Form {...form}>
        <form
          onSubmit={form.handleSubmit(onSubmit)}
          className="flex flex-col gap-4"
        >
          {FIELDS.map(({ name, label }) => (
            <FormField
              key={name}
              control={form.control}
              name={name}
              render={({ field }) =>
                editMode ? (
                  <FormItem>
                    <FormLabel>{label}</FormLabel>
                    <FormControl>
                      <Input type="text" {...field} />
                    </FormControl>
                    <FormMessage />
                  </FormItem>
                ) : (
                  <FormItem>
                    <FormLabel>{label}</FormLabel>
                    <p
                      className={cn(
                        "py-2 truncate max-w-sm",
                        !field.value && "text-muted-foreground",
                      )}
                    >
                      {field.value || "N/A"}
                    </p>
                  </FormItem>
                )
              }
            />
          ))}

          <div className="flex gap-3">
            {editMode ? (
              <>
                <LoadingButton
                  type="submit"
                  loading={mutation.isPending}
                  disabled={!form.formState.isDirty}
                >
                  Save
                </LoadingButton>
                <Button
                  type="button"
                  variant="outline"
                  onClick={onCancel}
                  disabled={mutation.isPending}
                >
                  Cancel
                </Button>
              </>
            ) : (
              <Button type="button" onClick={toggleEditMode}>
                Edit
              </Button>
            )}
          </div>
        </form>
      </Form>
    </div>
  )
}

export default ProfileDetails
